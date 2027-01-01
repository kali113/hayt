//! The mouse as a stick, so that the way of the hand is the angle of the camera, adapted from earlier
//! GPL-3.0-or-later projects (see NOTICE).
//!
//! Where the title's camera is hooked (`title_controls`) the mouse turns it directly and nothing here runs. Everywhere
//! else (`HAYT_MOUSE_CAMERA=stick`, the Xbox layout, an executable that is not recognised, the map) the title only sees
//! a stick, whose place sets a speed, and not evenly: near the centre it hardly turns, at the edge it is quick. The
//! curves below are the title's own, measured from outside at its default controller settings: on foot ([`CAMERA`]),
//! aiming a weapon ([`AIM`], measured with a pistol) and on the map ([`MAP`]). [`Turn`] goes back through them, from the
//! speed the hand asks for to the stick that gives it, and pays out over the next moments what the title is too slow
//! for. Nothing here depends on the Mac's GPU family.
//!
//! Whether a weapon is up is seen by the field of view the title gives its upscaler ([`Eye`]).
//!
//! `HAYT_MOUSE_DEADZONE` set to a value brings back the plain velocity stick, the only one it has a meaning for.

use std::collections::VecDeque;

/// Degrees the camera turns for each point of the mouse at speed 1.
const DEGREES_A_POINT: f64 = 0.10;
/// The camera's speed up and down as a share of its speed to the side, on foot and with a weapon up.
const UPRIGHT: f64 = 0.6;
const AIM_UPRIGHT: f64 = 0.39;
/// The view is at most this wide, against its rest, with a weapon up. Bare hands narrow it too (0.89) and keep the
/// curve of walking; a pistol gives 0.75.
const WITH_A_WEAPON: f64 = 0.85;
/// Through a scope the view is narrower still. The mouse gets no slower than this, since the title's own speed there
/// was not measured.
const NEAREST: f64 = 0.5;

/// What the stick moves, as measured.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Moves {
    /// (stick, speed per second); at the first place and below it nothing moves.
    at: &'static [(f64, f64)],
    /// Between two places the speed goes with this power of the way.
    bend: i32,
    /// How much speed it gains in a second. It stops at once.
    rises: f64,
    /// How long after the hand has stopped the rest of its way may still come, in seconds.
    latest: f64,
    /// A hand that turns round drops the rest of its way. Not where the title is slow to get going: there every motion
    /// leaves a rest, and a small correction would lose what was aimed at, so the way back only counts against it.
    forgets: bool,
}

/// The camera on foot, in degrees to the side.
const CAMERA: Moves = Moves { at: &[(0.22, 0.0), (1.0, 140.0)], bend: 3, rises: 900.0, latest: 0.24, forgets: true };
/// The camera with a weapon up.
const AIM: Moves = Moves {
    at: &[(0.25, 0.0), (0.35, 0.95), (0.45, 3.1), (0.55, 6.8), (0.65, 11.8), (0.75, 20.9), (0.85, 42.5), (1.0, 93.0)],
    bend: 2,
    rises: 200.0,
    latest: 0.3,
    forgets: false,
};
/// The map under its crosshair, in widths of the picture.
const MAP: Moves = Moves { at: &[(0.206, 0.0), (1.0, 0.465)], bend: 1, rises: 1.75, latest: 0.5, forgets: false };
/// On the map a point of the mouse is about a point of the screen, as for the pointer. The map lies back, so up and
/// down it goes by slower, by this share.
const MAP_UPRIGHT: f64 = 0.7;
const MAP_GAIN: Gain = [1.0 / 1800.0, 1.0 / 1800.0 / MAP_UPRIGHT];
/// Up to so many points back are a hand that trembles as it stops, not one that turns round.
const TREMBLE: f64 = 3.0;

fn on_says(deadzone: Option<&str>) -> bool {
    deadzone.is_none_or(|v| v.trim().is_empty())
}

/// The curves are used, as there is no `HAYT_MOUSE_DEADZONE`.
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_says(std::env::var("HAYT_MOUSE_DEADZONE").ok().as_deref()))
}

/// What the mouse moves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Drives {
    #[default]
    Camera,
    /// The map's crosshair.
    Map,
    /// A bare stick (menus, minigames, the weapon wheel).
    Stick,
}

impl Drives {
    /// `paused`: the controls have the mouse on a wheel, a stick or the map.
    pub(super) fn of(title: crate::title_controls::Title, paused: bool) -> Drives {
        if title.map {
            Drives::Map
        } else if paused || !title.playing {
            Drives::Stick
        } else {
            Drives::Camera
        }
    }
}

/// What the player was doing at the last poll.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct At {
    pub(super) drives: Drives,
    /// The aim trigger is held, and the player is not at the controls of a vehicle.
    pub(super) aims: bool,
    /// The width of the view as a share of its width at rest, while aiming: 1 down to [`NEAREST`].
    pub(super) near: f64,
    /// The controls' speed (sensitivity, aiming, zoom), over the mouse speed.
    pub(super) speed: f64,
}

impl Default for At {
    fn default() -> At {
        At { drives: Drives::Camera, aims: false, near: 1.0, speed: 1.0 }
    }
}

impl At {
    /// A weapon is up and the view has narrowed for it: the title turns by [`AIM`].
    fn armed(&self) -> bool {
        self.aims && self.near < WITH_A_WEAPON
    }
}

/// The vertical field of view in degrees that the title last gave its upscaler.
pub(super) fn sees() -> Option<f32> {
    #[cfg(windows)]
    return hayt_gpu::external::field_of_view();
    #[cfg(not(windows))]
    None
}

/// How far the view has narrowed for aiming, from the field of view of every frame.
#[derive(Default)]
pub(super) struct Eye {
    /// The field of view without aiming.
    rest: Option<f32>,
    /// When it was last at rest, or the player last aimed.
    held: u64,
}

impl Eye {
    /// A narrower view is a new rest only after this long without aiming (microseconds): it takes a while to widen
    /// again, and cuts show other views for a moment.
    const LASTS: u64 = 1_000_000;

    /// [`At::near`] at `now`.
    pub(super) fn step(&mut self, aims: bool, sees: Option<f32>, now: u64) -> f64 {
        let Some(sees) = sees.filter(|v| (1.0..179.0).contains(v)) else { return 1.0 };
        // Aiming only ever narrows the view, so a wider one is its rest even with the trigger held.
        let nearer = self.rest.is_some_and(|rest| sees < rest);
        if aims || !nearer {
            self.held = now;
        }
        let rest = self.rest.filter(|_| nearer && now.saturating_sub(self.held) <= Self::LASTS).unwrap_or(sees);
        self.rest = Some(rest);
        let half = |v: f32| f64::from(v / 2.0).to_radians().tan();
        if aims { (half(sees) / half(rest)).clamp(NEAREST, 1.0) } else { 1.0 }
    }
}

/// The mouse's speed: its motion over the last 40 ms, or over a frame of the title's where that is longer, so that each
/// step of the hand counts in a frame and the camera stops when the hand does.
#[derive(Default)]
struct MouseSpeed {
    /// Per poll: its end and length (microseconds) and the motion in it.
    polls: VecDeque<(u64, u64, f64, f64)>,
    /// More than slow, fine aiming since the hand last rested.
    fast: bool,
}

impl MouseSpeed {
    const SPAN: u64 = 40_000;
    const LONGEST: u64 = 100_000;

    /// The speed (px/s) at `now`, after `dx`, `dy` since the last call, for a title that reads every `frame`.
    fn step(&mut self, now: u64, dx: f64, dy: f64, frame: u64) -> (f64, f64) {
        let took = self.polls.back().map_or(8_000, |p| now.saturating_sub(p.0)).clamp(1_000, Self::LONGEST);
        self.polls.push_back((now, took, dx, dy));
        while self.polls.front().is_some_and(|p| p.0 + 2 * Self::LONGEST < now) {
            self.polls.pop_front();
        }
        // The motion of the last `span`, of a poll it cuts its share.
        let over = |span: u64| {
            self.polls.iter().fold((0.0, 0.0), |(x, y), &(end, took, dx, dy)| {
                let share = (end + span).saturating_sub(now).min(took) as f64 / took as f64;
                (x + dx * share, y + dy * share)
            })
        };
        let mut span = 2 * frame.clamp(Self::SPAN, Self::LONGEST);
        let (mut x, mut y) = over(span);
        // Up to three steps in twice the time are slow, fine aiming, which would come and go over once the time.
        self.fast |= x.hypot(y) > 3.0;
        if self.fast {
            span /= 2;
            (x, y) = over(span);
            if (x, y) == (0.0, 0.0) {
                // At rest: the last steps of a fast motion are not to come back as a slow one.
                self.polls.drain(..self.polls.len() - 1);
                self.fast = false;
            }
        }
        let seconds = span as f64 * 1e-6;
        (x / seconds, y / seconds)
    }
}

/// How far the camera turns, or the map goes, for a point of the mouse to the side and up and down, in the measure of
/// the way to the side: up and down the title is slower, which this makes up for.
type Gain = [f64; 2];

/// `sens`: the mouse speed. The narrower the view, the less a point turns, so it stays the same way over the picture.
fn gain(sens: f64, at: At) -> Gain {
    let side = DEGREES_A_POINT * sens * at.speed * if at.aims { at.near } else { 1.0 };
    [side, side / if at.armed() { AIM_UPRIGHT } else { UPRIGHT }]
}

/// How much of the speed `has` goes the way `to`: none where that is the other side.
fn along(has: [f64; 2], to: [f64; 2]) -> f64 {
    let long = to[0].hypot(to[1]);
    if long > 0.0 { ((has[0] * to[0] + has[1] * to[1]) / long).max(0.0) } else { 0.0 }
}

/// The place of the stick at which that moves so much in a second (down positive, as the mouse has it).
fn stick([x, y]: [f64; 2], moves: &Moves) -> (f32, f32) {
    let speed = x.hypot(y);
    if !speed.is_finite() || speed <= 0.0 {
        return (0.0, 0.0);
    }
    let far = moves.place(speed);
    ((x / speed * far) as f32, (-y / speed * far) as f32)
}

impl Moves {
    /// All the way out.
    fn fastest(&self) -> f64 {
        self.at[self.at.len() - 1].1
    }

    /// How far out the stick gives `speed`.
    fn place(&self, speed: f64) -> f64 {
        let root = |v: f64| v.powf(1.0 / f64::from(self.bend));
        let next = self.at.iter().position(|at| at.1 >= speed).unwrap_or(self.at.len() - 1).max(1);
        let ((from, slow), (to, quick)) = (self.at[next - 1], self.at[next]);
        (from + (to - from) * (root(speed) - root(slow)) / (root(quick) - root(slow))).min(1.0)
    }

    /// How much it moves in `seconds` at most, if it has the speed `has` as they begin.
    fn most(&self, has: f64, seconds: f64) -> f64 {
        let up = ((self.fastest() - has) / self.rises).clamp(0.0, seconds);
        has.min(self.fastest()) * up + self.rises * up * up / 2.0 + self.fastest() * (seconds - up)
    }
}

/// The mouse on its way to the stick.
#[derive(Default)]
pub(super) struct Turn {
    speed: MouseSpeed,
    /// What it moved at the last poll was the map.
    map: bool,
    /// What the hand has moved and the title could not follow yet, in points to the side and down.
    open: [f64; 2],
    /// How far the hand has gone back against it since.
    back: [f64; 2],
    /// The speed the stick asked for at the last poll, in the measure of the way to the side.
    has: [f64; 2],
    /// When the title last read the stick, as far as that is known, and what it asked for then.
    seen: (u64, [f64; 2]),
    /// The last poll, and the last one at which the hand moved.
    last: Option<u64>,
    moved: u64,
}

impl Turn {
    /// The stick at `now`, after the mouse has moved by `motion` since the last call, for a title that reads every
    /// `frame` (microseconds).
    pub(super) fn step(&mut self, now: u64, motion: [f64; 2], frame: u64, sens: f64, at: At) -> (f32, f32) {
        // What was still to come for the camera is nothing to the map, and the other way round.
        let map = at.drives == Drives::Map;
        if self.map != map {
            *self = Turn { map, ..Turn::default() };
        }
        let (gain, moves) = if map { (MAP_GAIN, MAP) } else { (gain(sens, at), if at.armed() { AIM } else { CAMERA }) };
        // No speed at all (`sensitivity = 0`): the stick rests, and nothing waits for a speed that could pay it out.
        // Dividing by it below would leave 0/0 behind.
        if gain.iter().any(|g| *g == 0.0) {
            *self = Turn { map, ..Turn::default() };
            return (0.0, 0.0);
        }
        self.turn(now, motion, frame, gain, &moves)
    }

    fn turn(&mut self, now: u64, motion: [f64; 2], frame: u64, gain: Gain, moves: &Moves) -> (f32, f32) {
        let took = self.last.map_or(8_000, |last| now.saturating_sub(last)).clamp(1_000, MouseSpeed::LONGEST);
        self.last = Some(now);
        let motion = motion.map(|d| if d.is_finite() { d } else { 0.0 });
        for ((open, back), moved) in self.open.iter_mut().zip(&mut self.back).zip(motion) {
            if *open * moved < 0.0 {
                *back += moved.abs();
                if *back > TREMBLE && moves.forgets {
                    (*open, *back) = (0.0, 0.0);
                }
            } else if moved != 0.0 {
                *back = 0.0;
            }
        }
        // The speed's own span comes out of the time the rest has.
        let span = frame.clamp(MouseSpeed::SPAN, MouseSpeed::LONGEST) as f64 * 1e-6;
        if motion != [0.0; 2] {
            self.moved = now;
        } else if now.saturating_sub(self.moved) as f64 * 1e-6 > moves.latest - span {
            self.open = [0.0; 2];
        }
        let due = [self.open[0] + motion[0], self.open[1] + motion[1]];
        let way = [due[0] * gain[0], due[1] * gain[1]];
        let angle = way[0].hypot(way[1]);
        // What the title can do at its fastest goes on to it; the rest waits, no longer than `latest`.
        let seconds = took as f64 * 1e-6;
        let most = moves.fastest() * seconds;
        let goes = if angle > most { most / angle } else { 1.0 };
        let (rest, room) = (angle * (1.0 - goes), moves.most(along(self.has, way), moves.latest - span));
        let stays = (1.0 - goes) * if rest > room { room / rest } else { 1.0 };
        self.open = due.map(|d| d * stays);
        let (x, y) = self.speed.step(now, due[0] * goes, due[1] * goes, frame);
        let mut asks = [x * gain[0], y * gain[1]];
        // The camera only gains speed so fast, so the stick asks for no more than that, and what this takes away waits
        // too. By the smoothed speed, not the single steps: a poll at which the mouse says nothing is no hand that stops.
        let (wants, can) = (asks[0].hypot(asks[1]), along(self.has, asks) + moves.rises * seconds);
        if wants > can {
            for i in [0, 1] {
                self.open[i] += asks[i] * (1.0 - can / wants) * seconds / gain[i];
                asks[i] *= can / wants;
            }
        }
        self.has = asks;
        // The title reads once a frame. Where it finds more speed than before, its camera needs until about the next
        // read to get there and misses half of the gain meanwhile, which comes after.
        let long = frame.min(MouseSpeed::LONGEST);
        if now.saturating_sub(self.seen.0) >= long {
            for i in [0, 1] {
                let (was, to) = (self.seen.1[i], asks[i]);
                let more = to.abs() - if was * to > 0.0 { was.abs().min(to.abs()) } else { 0.0 };
                let misses = more * (more / moves.rises).min(long as f64 * 1e-6) / 2.0;
                self.open[i] += misses.copysign(to) / gain[i];
            }
            self.seen = (now, asks);
        }
        stick(asks, moves)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How fast the title's camera turns with the stick there, in degrees a second to the side and down. The numbers stand
    /// here once more and not by their names, for they are what was measured.
    fn camera((x, y): (f32, f32)) -> [f64; 2] {
        let (x, y) = (f64::from(x), f64::from(y));
        let far = x.hypot(y);
        if far <= 0.22 {
            return [0.0; 2];
        }
        let speed = 140.0 * ((far.min(1.0) - 0.22) / 0.78).powi(3);
        [speed * x / far, speed * -y / far * 0.6]
    }

    /// The same while the player aims with a weapon, as it was measured with a pistol, and from one place to the next by the
    /// root of the speed.
    fn weapon((x, y): (f32, f32)) -> [f64; 2] {
        const IS: [(f64, f64); 8] = [(0.25, 0.0), (0.35, 0.95), (0.45, 3.1), (0.55, 6.8), (0.65, 11.8), (0.75, 20.9), (0.85, 42.5), (1.0, 93.0)];
        let (x, y) = (f64::from(x), f64::from(y));
        let far = x.hypot(y).min(1.0);
        let Some(next) = IS.iter().position(|at| at.0 >= far).filter(|&n| n > 0) else { return [0.0; 2] };
        let ((from, slow), (to, quick)) = (IS[next - 1], IS[next]);
        let speed = (slow.sqrt() + (quick.sqrt() - slow.sqrt()) * (far - from) / (to - from)).powi(2);
        [speed * x / far, speed * -y / far * 0.39]
    }

    /// How far the camera turns in `long` seconds with the speed `has` as they begin, to be `to`: it gets faster by `rises`
    /// in a second, and slower at once.
    fn ramp(has: &mut f64, to: f64, rises: f64, long: f64) -> f64 {
        let from = if *has * to > 0.0 { has.abs().min(to.abs()) } else { 0.0 };
        let up = ((to.abs() - from) / rises).min(long);
        let end = from + rises * up;
        *has = end * to.signum();
        ((from + end) / 2.0 * up + to.abs() * (long - up)) * to.signum()
    }

    /// The same for the title's map, in widths of the picture. Measured to the side: 0.055, 0.115, 0.173, 0.233, 0.291 and
    /// 0.379 of them with the stick at 0.3, 0.4, 0.5, 0.6, 0.7 and 0.85, and 0.461 all the way out.
    fn map((x, y): (f32, f32)) -> [f64; 2] {
        let (x, y) = (f64::from(x), f64::from(y));
        let far = x.hypot(y);
        if far <= 0.206 {
            return [0.0; 2];
        }
        let speed = 0.465 * (far.min(1.0) - 0.206) / 0.794;
        [speed * x / far, speed * -y / far * 0.7]
    }

    #[test]
    fn the_map_goes_as_it_was_measured() {
        for (at, is) in [(0.3, 0.055), (0.4, 0.115), (0.5, 0.173), (0.6, 0.233), (0.7, 0.291), (0.85, 0.379), (1.0, 0.461)] {
            assert!((map((at, 0.0))[0] - is).abs() < 0.005, "{at}: {}", map((at, 0.0))[0]);
        }
    }

    /// Numbers that look like chance and are the same in every run: 0 to 1.
    struct Chance(u64);
    impl Chance {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as f64 / (1u64 << 31) as f64
        }
    }

    /// A title at `fps` that reads the stick once a frame and turns its camera for the length of it. The mouse says something
    /// every 8 ms, in whole points. It is asked about every 8 ms and right before the title looks, so now and then there is
    /// nothing new. `uneven`: by what share its frames and the polls are longer or shorter than they should be.
    struct Title {
        now: u64,
        poll: u64,
        chance: Chance,
        uneven: f64,
        frame: f64,
        read: u64,
        next: u64,
        told: u64,
        turn: Turn,
        gain: Gain,
        moves: Moves,
        does: fn((f32, f32)) -> [f64; 2],
        rises: [f64; 2],
        has: [f64; 2],
        given: [f64; 2],
        moved: [f64; 2],
        says: u64,
        /// What the camera has turned, and when the stick was last out of its rest.
        turned: [f64; 2],
        out: u64,
        /// The stick as the title found it.
        stick: (f32, f32),
    }

    impl Title {
        fn new(fps: f64, uneven: f64, seed: u64) -> Title {
            let mut chance = Chance(seed);
            chance.next();
            let (frame, now) = (1e6 / fps, 1_000_000);
            // Spread over the frame, so that no hand keeps step with the title by chance.
            let next = now + (((seed as f64 + chance.next()) / 24.0).fract() * frame) as u64;
            Title {
                now, poll: now + (seed * 8_000) / 24, chance, uneven, frame, read: now, next, told: frame as u64, turn: Turn::default(),
                gain: gain(1.0, At::default()), moves: CAMERA, does: camera, rises: [900.0, 540.0], has: [0.0; 2], given: [0.0; 2], moved: [0.0; 2], says: now + (seed * 5_000) % 8_000, turned: [0.0; 2], out: 0, stick: (0.0, 0.0),
            }
        }

        fn with_the_map(self) -> Title {
            Title { gain: MAP_GAIN, moves: MAP, does: map, rises: [1.75, 1.75 * 0.7], ..self }
        }

        fn with_a_weapon(self) -> Title {
            Title { gain: gain(1.0, WEAPON), moves: AIM, does: weapon, rises: [200.0, 78.0], ..self }
        }

        fn ask(&mut self) -> (f32, f32) {
            let whole = if self.says <= self.now { self.moved.map(f64::trunc) } else { self.given };
            while self.says <= self.now {
                self.says += 8_000;
            }
            let motion = [whole[0] - self.given[0], whole[1] - self.given[1]];
            self.given = whole;
            let stick = self.turn.turn(self.now, motion, self.told, self.gain, &self.moves);
            if stick != (0.0, 0.0) {
                self.out = self.now;
            }
            stick
        }

        fn about(&mut self, long: f64) -> u64 {
            (long * (1.0 + self.uneven * (2.0 * self.chance.next() - 1.0))) as u64
        }

        /// The hand goes at `speed` points a second for `seconds`.
        fn goes(&mut self, speed: [f64; 2], seconds: f64) -> &mut Title {
            let end = self.now + (seconds * 1e6) as u64;
            while self.now < end {
                if self.poll <= self.now {
                    self.poll = self.now + self.about(8_000.0);
                }
                let to = self.poll.min(self.next).min(end);
                let took = (to - self.now) as f64 * 1e-6;
                self.now = to;
                (0..2).for_each(|i| self.moved[i] += speed[i] * took);
                let stick = self.ask();
                if to == self.next {
                    let long = (to - self.read) as f64 * 1e-6;
                    self.stick = stick;
                    let rate = (self.does)(stick);
                    (0..2).for_each(|i| self.turned[i] += ramp(&mut self.has[i], rate[i], self.rises[i], long));
                    (self.told, self.read) = (to - self.read, to);
                    self.next = self.read + self.about(self.frame);
                }
            }
            self
        }
    }

    const WEAPON: At = At { drives: Drives::Camera, aims: true, near: 0.75, speed: 1.0 };
    const EVEN: [f64; 2] = [0.0, 0.15];
    const FPS: [f64; 5] = [10.0, 15.0, 20.0, 30.0, 60.0];

    /// What the camera turned over what the hand moved, the middle of 24 beginnings within a frame, and the furthest off.
    fn shares(fps: f64, uneven: f64, speed: [f64; 2], seconds: f64) -> [[f64; 2]; 2] {
        let all: Vec<[f64; 2]> = (0..24)
            .map(|seed| {
                let mut title = Title::new(fps, uneven, seed);
                title.goes([0.0; 2], 0.2).goes(speed, seconds).goes([0.0; 2], 0.5);
                [0, 1].map(|i| if speed[i] == 0.0 { 1.0 + title.turned[i] } else { title.turned[i] / (title.given[i] * 0.10) })
            })
            .collect();
        [0, 1].map(|i| {
            let middle = all.iter().map(|a| a[i]).sum::<f64>() / all.len() as f64;
            [middle, all.iter().map(|a| a[i]).fold(1.0, |far: f64, a| if (a - 1.0).abs() > (far - 1.0).abs() { a } else { far })]
        })
    }

    #[test]
    fn the_way_of_the_mouse_is_the_angle_of_the_camera() {
        for fps in FPS {
            for uneven in EVEN {
                for speed in [20.0f64, 50.0, 100.0, 200.0, 350.0, 500.0, 700.0, 1_300.0, 3_000.0] {
                    for (x, y) in [(1.0, 0.0), (0.0, 1.0), (0.8, 0.6), (-0.6, 0.8), (-1.0, 0.0), (0.0, -1.0)] {
                        // Quicker than the camera, up and down it is slower: as short a way as its run-up can do in time.
                        let there = 0.10 * speed * f64::hypot(x, y / 0.6);
                        let seconds = if speed < 100.0 { 3.0 } else if there < 130.0 { 1.0 } else { 7.0 / there };
                        for [middle, far] in shares(fps, uneven, [x * speed, y * speed], seconds) {
                            let what = format!("{speed} ({x}, {y}) at {fps} fps, uneven {uneven}: {middle}, {far}");
                            // The single steps of a slow hand come unevenly, and each time this camera has a run-up.
                            if speed < 200.0 {
                                assert!((middle - 1.0).abs() < 0.06, "{what}");
                            } else if there < 130.0 {
                                assert!((middle - 1.0).abs() < 0.06 && (far - 1.0).abs() < 0.15, "{what}");
                            } else {
                                // At 10 fps such a jerk is over within a third of a frame.
                                assert!((middle - 1.0).abs() < if fps < 15.0 { 0.10 } else { 0.08 }, "{what}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// An even hand turns the camera evenly, frame for frame, though the mouse says something at one poll and nothing at the
    /// next.
    #[test]
    fn an_even_hand_turns_the_camera_evenly() {
        for fps in [30.0, 60.0] {
            for speed in [200.0, 400.0, 800.0] {
                for (what, point) in [("foot", 0.10), ("weapon", 0.075), ("map", 1.0 / 1800.0)] {
                    let title = Title::new(fps, 0.05, 3);
                    let mut title = match what {
                        "weapon" => title.with_a_weapon(),
                        "map" => title.with_the_map(),
                        _ => title,
                    };
                    title.goes([speed, 0.0], 1.0);
                    let asks = (speed * point).min(title.moves.fastest());
                    let off: Vec<f64> = (0..200)
                        .map(|_| {
                            let next = title.next;
                            title.goes([speed, 0.0], (next - title.now) as f64 * 1e-6);
                            (title.does)(title.stick)[0] / asks - 1.0
                        })
                        .collect();
                    let spread = (off.iter().map(|o| o * o).sum::<f64>() / off.len() as f64).sqrt();
                    assert!(spread < 0.12 && off.iter().all(|o| o.abs() < 0.35), "{what}, {speed} at {fps} fps: {spread}, {off:.2?}");
                }
            }
        }
    }

    /// With a weapon in the hand the camera is near and slow, and the way of the mouse is still the way over the picture.
    #[test]
    fn a_weapon_goes_where_the_hand_does() {
        for (stick, is) in [(0.35, 0.95), (0.45, 3.1), (0.65, 11.8), (0.85, 42.5), (1.0, 93.0)] {
            assert!((weapon((stick, 0.0))[0] - is).abs() < 0.01 * is + 0.01, "{stick}: {}", weapon((stick, 0.0))[0]);
        }
        for fps in [15.0, 30.0, 60.0] {
            for uneven in EVEN {
                for speed in [20.0f64, 50.0, 100.0, 200.0, 400.0, 700.0] {
                    for (x, y) in [(1.0, 0.0), (0.0, 1.0), (0.8, 0.6), (-0.6, 0.8)] {
                        // No faster than the camera can.
                        let there = 0.075 * speed * f64::hypot(x, y / 0.39);
                        if there > 85.0 {
                            continue;
                        }
                        let seconds = if speed < 100.0 { 3.0 } else { 1.2 };
                        let all: Vec<[f64; 2]> = (0..24)
                            .map(|seed| {
                                let mut title = Title::new(fps, uneven, seed).with_a_weapon();
                                title.goes([0.0; 2], 0.2).goes([x * speed, y * speed], seconds).goes([0.0; 2], 0.6);
                                [0, 1].map(|i| title.turned[i] - title.given[i] * 0.075)
                            })
                            .collect();
                        for i in [0, 1] {
                            let off = all.iter().map(|a| a[i]).sum::<f64>() / 24.0;
                            assert!(off.abs() < 0.10 * 0.075 * speed * seconds, "{speed} ({x}, {y}) at {fps} fps, uneven {uneven}: {off} degrees off");
                        }
                    }
                }
            }
        }
        // As on foot it stands soon after a flick.
        let mut title = Title::new(30.0, 0.0, 7).with_a_weapon();
        title.goes([0.0; 2], 0.2).goes([3_000.0, 0.0], 0.1);
        let stops = title.now;
        title.goes([0.0; 2], 2.0);
        assert!(title.out - stops <= 310_000 && title.turned[0] > 9.0, "{}, {}", title.out - stops, title.turned[0]);
    }

    /// `sensitivity = 0` in `controls.ini` asks for no camera at all, not for 0/0: the stick rests, and once the speed
    /// is back the camera turns again while the hand is still moving.
    #[test]
    fn no_speed_at_all_leaves_nothing_behind() {
        for sens in [0.0, -0.0] {
            for drives in [Drives::Camera, Drives::Map] {
                let at = At { drives, speed: sens, ..At::default() };
                let mut turn = Turn::default();
                for n in 1..50 {
                    assert_eq!(turn.step(n * 8_000, [5.0, 3.0], 33_000, 1.0, At { drives: Drives::Camera, ..at }), (0.0, 0.0));
                }
                assert!(turn.open.iter().chain(&turn.has).chain(&turn.seen.1).all(|v| v.is_finite()), "{:?}", (turn.open, turn.has, turn.seen));
                let back = At { speed: 1.0, drives: Drives::Camera, ..at };
                let moved = (50..60).map(|n| turn.step(n * 8_000, [5.0, 3.0], 33_000, 1.0, back)).last().unwrap();
                assert!(moved.0 > 0.0, "{sens}: {moved:?}");
            }
        }
    }

    /// How near the camera is, from what the title tells its upscaler.
    #[test]
    fn a_weapon_is_seen_by_the_camera() {
        let near = |eye: &mut Eye, aims, sees, at| eye.step(aims, sees, at);
        let mut eye = Eye::default();
        // Nothing told, or nothing to compare it with.
        assert_eq!(near(&mut eye, true, None, 0), 1.0);
        assert_eq!(near(&mut eye, true, Some(39.3), 0), 1.0);
        let mut eye = Eye::default();
        assert_eq!(near(&mut eye, false, Some(50.8), 0), 1.0);
        // It takes a while to come: until then the title still turns as on foot.
        assert_eq!(near(&mut eye, true, Some(50.8), 10_000), 1.0);
        let pistol = near(&mut eye, true, Some(39.3), 400_000);
        assert!((pistol - 0.752).abs() < 0.002, "{pistol}");
        assert!(At { near: pistol, ..WEAPON }.armed());
        // On the way back the camera is no rest yet, and who aims again has the same as before.
        assert_eq!(near(&mut eye, false, Some(42.0), 500_000), 1.0);
        assert_eq!(near(&mut eye, true, Some(39.3), 900_000), pistol);
        // Fists: a little nearer, and the camera turns as ever.
        assert_eq!(near(&mut eye, false, Some(50.8), 2_000_000), 1.0);
        let fists = near(&mut eye, true, Some(45.7), 2_400_000);
        assert!((fists - 0.888).abs() < 0.002 && !At { near: fists, ..WEAPON }.armed(), "{fists}");
        // Nonsense counts for nothing, nor does a camera that goes away.
        for bad in [f32::NAN, 0.0, -3.0, 180.0, f32::INFINITY] {
            assert_eq!(near(&mut eye, true, Some(bad), 2_500_000), 1.0);
            assert_eq!(near(&mut eye, false, Some(bad), 9_000_000), 1.0);
        }
        assert_eq!(near(&mut eye, true, Some(70.0), 9_100_000), 1.0);
        assert!(!At { aims: false, near: 0.5, ..WEAPON }.armed() && !At::default().armed());
    }

    /// What the weapon is compared with: the widest view of late.
    #[test]
    fn the_camera_at_rest_is_the_one_before_the_aiming() {
        let mut eye = Eye::default();
        let mut near = |aims, sees, at: f64| eye.step(aims, Some(sees), (at * 1e6) as u64);
        assert_eq!(near(false, 50.8, 1.0), 1.0);
        let pistol = near(true, 39.3, 1.1);
        // However long the aiming goes on.
        for n in 0..30 {
            assert_eq!(near(true, 39.3, 1.2 + f64::from(n) * 0.1), pistol, "{n}");
        }
        assert_eq!((near(false, 44.0, 5.0), near(true, 39.3, 5.05)), (1.0, pistol));
        // Another picture for a moment is no rest, and one that lasts is.
        assert_eq!((near(false, 50.8, 7.0), near(false, 37.9, 7.05), near(true, 39.3, 7.4)), (1.0, 1.0, pistol));
        assert_eq!((near(false, 50.8, 10.0), near(false, 39.7, 10.1), near(false, 39.7, 11.1)), (1.0, 1.0, 1.0));
        assert!(near(true, 39.3, 11.2) > 0.98);
        // It gets wider with the trigger held already: that was the rest, and the weapon is seen all the same.
        assert_eq!((near(true, 50.8, 11.3), near(true, 39.3, 11.6)), (1.0, pistol));
        // Through a scope the mouse gets slower only so far.
        assert!((near(true, 28.0, 11.7) - 0.525).abs() < 0.002);
        assert_eq!([20.0, 5.0, 1.0].map(|scope| near(true, scope, 11.8)), [0.5; 3]);
    }

    /// The crosshair goes over the picture as far as the pointer would over the screen, for every hand the map can follow.
    #[test]
    fn on_the_map_the_way_of_the_mouse_is_the_way_of_the_crosshair() {
        for fps in [15.0, 30.0, 60.0] {
            for uneven in EVEN {
                for speed in [20.0f64, 60.0, 200.0, 500.0] {
                    for (x, y) in [(1.0, 0.0), (0.0, 1.0), (0.8, -0.6), (-0.6, 0.8)] {
                        let seconds = if speed < 100.0 { 3.0 } else { 1.0 };
                        let all: Vec<[f64; 2]> = (0..24)
                            .map(|seed| {
                                let mut title = Title::new(fps, uneven, seed).with_the_map();
                                title.goes([0.0; 2], 0.2).goes([x * speed, y * speed], seconds).goes([0.0; 2], 0.6);
                                [0, 1].map(|i| title.turned[i] * 1800.0 - title.given[i])
                            })
                            .collect();
                        for i in [0, 1] {
                            let off = all.iter().map(|a| a[i]).sum::<f64>() / 24.0;
                            assert!(off.abs() < 0.06 * speed * seconds, "{speed} ({x}, {y}) at {fps} fps, uneven {uneven}: {off} points off");
                        }
                    }
                }
            }
        }
        // A flick: what it is too quick for comes for half a second, and then it stands.
        let mut title = Title::new(30.0, 0.0, 7).with_the_map();
        title.goes([0.0; 2], 0.2).goes([3_000.0, 0.0], 0.1);
        let stops = title.now;
        title.goes([0.0; 2], 2.0);
        assert!((title.turned[0] * 1800.0 - 300.0).abs() < 15.0, "{}", title.turned[0] * 1800.0);
        assert!(title.out - stops <= 510_000, "{}", title.out - stops);
        for (x, y) in [(20_000.0, 0.0), (0.0, 20_000.0)] {
            let mut title = Title::new(30.0, 0.0, 7).with_the_map();
            title.goes([0.0; 2], 0.2).goes([x, y], 0.3);
            let stops = title.now;
            title.goes([0.0; 2], 2.0);
            assert!((400_000..=510_000).contains(&(title.out - stops)), "{}", title.out - stops);
        }
    }

    /// Quicker than the camera: it goes as fast as it can, the rest comes after, and soon after the hand it stands still.
    #[test]
    fn the_rest_of_a_quick_hand_comes_and_ends_soon() {
        for fps in FPS {
            for speed in [[3_000.0, 0.0], [0.0, 1_800.0], [-2_400.0, 1_080.0], [20_000.0, 0.0]] {
                for seconds in [0.05, 0.1, 0.5, 2.0] {
                    let mut title = Title::new(fps, 0.0, 7);
                    title.goes([0.0; 2], 0.2).goes(speed, seconds);
                    let stops = title.now;
                    title.goes([0.0; 2], 2.0);
                    assert!(title.out > stops && title.out - stops <= 250_000, "{speed:?} for {seconds} s at {fps} fps: {} us", title.out - stops);
                    // In the measure of the way to the side: what the hand asks for, and the most that the camera can do.
                    let asks = 0.10 * speed[0].hypot(speed[1] / 0.6) * seconds;
                    let turned = title.turned[0].hypot(title.turned[1] / 0.6);
                    assert!(turned <= asks.min(140.0 * (seconds + 0.25)) * 1.06, "{speed:?} for {seconds} s at {fps} fps: {turned} of {asks}");
                    // A flick arrives where the camera can come so far, from its run-up and the title's next look on, and it
                    // goes where the hand went.
                    if asks < 0.75 * 140.0 * (seconds + 0.24 - 0.08 - 1.0 / fps) {
                        assert!(turned > asks * 0.9, "{speed:?} for {seconds} s at {fps} fps: {turned} of {asks}");
                    }
                    assert!((title.turned[0] * speed[1] - title.turned[1] * speed[0]).abs() < 0.02 * turned * speed[0].hypot(speed[1]), "{:?}", title.turned);
                }
            }
        }
    }

    /// A stick through polls of 8 ms, after each of `steps`.
    fn sticks(steps: impl IntoIterator<Item = [f64; 2]>) -> Vec<(f32, f32)> {
        let mut turn = Turn::default();
        (1..).zip(steps).map(|(n, step)| turn.turn(n * 8_000, step, 33_333, gain(1.0, At::default()), &CAMERA)).collect()
    }

    #[test]
    fn a_hand_that_turns_round_leaves_the_rest_behind() {
        // Forty polls of 30 points: a third of a second at more than twice what the camera can. Then back.
        let quick = || std::iter::repeat_n([30.0, 0.0], 40);
        let back = |step: f64| sticks(quick().chain(std::iter::repeat_n([step, 0.0], 40)))[40..].to_vec();
        for step in [-5.0, -2.0, -1.0] {
            let turns = back(step).iter().position(|s| s.0 < 0.0).unwrap();
            assert!(turns <= 9, "{step}: only after {turns} polls");
        }
        // It trembles as it stops: two points back take nothing but themselves.
        let after = |steps: &[f64]| {
            let all = quick().chain(steps.iter().map(|&x| [x, 0.0])).chain(std::iter::repeat_n([0.0; 2], 60));
            sticks(all)[40..].iter().map(|&s| camera(s)[0] * 0.008).sum::<f64>()
        };
        let still = after(&[0.0; 6]);
        assert!(still > 20.0, "{still}");
        assert!((still - after(&[-1.0, 0.0, -1.0, 0.0, 0.0, 0.0]) - 0.2).abs() < 0.1);
        // Little steps back, one now and one later, with the way ahead between them, are no way back either.
        assert!((still - after(&[-2.0, 1.0, -2.0, 1.0, -2.0, 0.0]) - 0.4).abs() < 0.1);
        // Up and down is another matter than to the side.
        let aside = sticks(quick().chain(std::iter::repeat_n([0.0, 5.0], 10)))[45];
        assert!(aside.0 > 0.3 && aside.1 < 0.0, "{aside:?}");
    }

    /// With a weapon and on the map the title is slow to get going, so there is something open after every quick step of the
    /// hand. Who corrects a flick by a little, or goes back all the way, arrives where the hand is.
    #[test]
    fn a_flick_that_is_corrected_arrives_where_the_hand_is() {
        for fps in [15.0, 30.0, 60.0] {
            for weapon in [true, false] {
                let title = |seed| if weapon { Title::new(fps, 0.15, seed).with_a_weapon() } else { Title::new(fps, 0.15, seed).with_the_map() };
                let point = if weapon { 0.075 } else { 1.0 / 1800.0 };
                for (there, back) in [([1_000.0, 0.0], [-200.0, 0.0]), ([1_000.0, 0.0], [-1_000.0, 0.0]), ([-500.0, 0.0], [100.0, 0.0]), ([0.0, 300.0], [0.0, -60.0])] {
                    let mut off = [0.0; 2];
                    for seed in 0..24 {
                        let mut title = title(seed);
                        title.goes([0.0; 2], 0.2).goes(there, 0.2).goes(back, 0.2);
                        let stops = title.now;
                        title.goes([0.0; 2], 0.8);
                        assert!(title.out - stops <= (title.moves.latest * 1e6) as u64 + 10_000, "{}", title.out - stops);
                        (0..2).for_each(|i| off[i] += (title.turned[i] / point - title.given[i]) / 24.0);
                    }
                    let way = there[0].hypot(there[1]) * 0.2;
                    assert!(off[0].hypot(off[1]) < 0.05 * way, "{there:?}, {back:?} at {fps} fps, weapon {weapon}: {off:?} points off");
                }
            }
        }
    }

    #[test]
    fn a_hand_at_rest_is_a_stick_at_rest() {
        assert!(sticks(std::iter::repeat_n([0.0; 2], 200)).iter().all(|&s| s == (0.0, 0.0)));
        // After any motion there is an end, and nothing comes back.
        for step in [[1.0, 0.0], [0.0, -1.0], [7.0, 3.0], [60.0, 0.0]] {
            let all = sticks(std::iter::repeat_n(step, 25).chain(std::iter::repeat_n([0.0; 2], 100)));
            let last = all.iter().rposition(|&s| s != (0.0, 0.0)).unwrap();
            assert!((25..=25 + 31).contains(&last), "{step:?}: {last}");
            assert!(all[1..=last].iter().all(|&s| s != (0.0, 0.0)), "{step:?}: it stood still on the way");
        }
        // Nonsense moves nothing, and what comes after it does.
        for bad in [f64::NAN, f64::INFINITY] {
            let all = sticks([[bad, 0.0], [0.0, bad], [5.0, 0.0]]);
            assert!(all[..2].iter().all(|&s| s == (0.0, 0.0)) && all[2].0 > 0.2, "{all:?}");
        }
    }

    #[test]
    fn the_stick_gives_the_speed_that_is_asked_for() {
        let stick = |speed| super::stick(speed, &CAMERA);
        assert_eq!(stick([0.0, 0.0]), (0.0, 0.0));
        for speed in [0.5, 2.0, 5.0, 16.0, 50.0, 139.0] {
            for (x, y) in [(1.0, 0.0), (0.0, 1.0), (-0.6, 0.8), (0.8, -0.6)] {
                let [side, down] = camera(stick([x * speed, y * speed]));
                assert!((side - x * speed).abs() < 0.001 * speed && (down / 0.6 - y * speed).abs() < 0.001 * speed, "{speed} ({x}, {y}): {side}, {down}");
            }
        }
        // So it is with a weapon and on the map, up and down each in its own measure.
        for (moves, does, upright, most) in [(&AIM, weapon as fn((f32, f32)) -> [f64; 2], 0.39, 92.0), (&MAP, map, 0.7, 0.46)] {
            for speed in [0.01, 0.05, 0.2, 0.5, 0.8, 1.0].map(|share| share * most) {
                let [side, down] = does(super::stick([0.6 * speed, 0.8 * speed], moves));
                assert!((side - 0.6 * speed).abs() < 0.001 * speed && (down / upright - 0.8 * speed).abs() < 0.001 * speed, "{speed}: {side}, {down}");
            }
        }
        // Never further out than the edge, and down on the table is down for the camera.
        let far = stick([900.0, 1_200.0]);
        assert!((far.0 - 0.6).abs() < 1e-6 && (far.1 + 0.8).abs() < 1e-6, "{far:?}");
        // As fast as before at 500 points a second, and the slow hand is heard.
        let before = |v: f64| camera(super::super::mouse_velocity_stick(v, 0.0, 1.0, super::super::DEFAULT_MOUSE_DEADZONE))[0];
        assert!((before(500.0) - 50.0).abs() < 10.0, "{}", before(500.0));
        assert!(before(100.0) < 2.0 && before(700.0) > 130.0);
    }

    #[test]
    fn what_the_mouse_moves_follows_the_title() {
        use crate::title_controls::Title;
        let play = Title { playing: true, ..Title::default() };
        assert_eq!(Drives::of(play, false), Drives::Camera);
        assert_eq!(Drives::of(play, true), Drives::Stick);
        assert_eq!(Drives::of(Title::default(), false), Drives::Stick);
        // The controls pause the camera on the map too.
        assert_eq!(Drives::of(Title { map: true, ..play }, true), Drives::Map);
    }

    #[test]
    fn the_controls_speeds_count() {
        let near = |a: Gain, b: Gain| (0..2).all(|i| (a[i] - b[i]).abs() < 1e-12);
        let aims = At { aims: true, ..At::default() };
        assert!(near(gain(1.0, At::default()), [0.10, 0.10 / 0.6]));
        assert!(near(gain(2.0, At { speed: 1.5, ..At::default() }), [0.30, 0.30 / 0.6]));
        // A narrower view turns less, and with a weapon up the title is slower still up and down.
        assert!(near(gain(1.0, At { near: 0.9, ..aims }), [0.09, 0.09 / 0.6]));
        assert!(near(gain(2.0, At { near: 0.5, speed: 0.5, ..aims }), [0.05, 0.05 / 0.39]));
        // Only a dead zone of the player's own brings the velocity stick back.
        assert!(on_says(None) && on_says(Some(" ")));
        assert!(!on_says(Some("0")) && !on_says(Some("0.16")));
    }

    /// The mouse goes by the curve that the title has at that moment.
    #[test]
    fn who_aims_with_a_weapon_has_its_curve() {
        for (at, does, point) in [(At::default(), camera as fn((f32, f32)) -> [f64; 2], 0.10), (WEAPON, weapon, 0.075), (At { near: 0.9, ..WEAPON }, camera, 0.09)] {
            let mut turn = Turn::default();
            // 250 points a second for a second.
            let last = (1..=125).map(|n| turn.step(n * 8_000, [2.0, 0.0], 33_333, 1.0, at)).last().unwrap();
            let asks = point * 250.0;
            assert!((does(last)[0] - asks).abs() < 0.05 * asks, "{at:?}: {last:?}, {asks}");
        }
    }

    /// The camera's speeds do not count on the map, and neither leaves the other anything of its way.
    #[test]
    fn the_map_and_the_camera_leave_each_other_nothing() {
        let mut turn = Turn::default();
        let mut now = 0;
        let mut step = |turn: &mut Turn, x: f64, sens: f64, at: At| {
            now += 8_000;
            turn.step(now, [x, 0.0], 33_333, sens, at).0
        };
        let (foot, on_map) = (At::default(), At { drives: Drives::Map, ..At::default() });
        for _ in 0..40 {
            step(&mut turn, 400.0, 1.0, foot);
        }
        assert!(turn.open[0] > 100.0);
        assert_eq!(step(&mut turn, 0.0, 1.0, on_map), 0.0);
        assert_eq!((turn.open, turn.map), ([0.0; 2], true));
        // 250 points a second are 0.14 widths of the picture, whatever the camera's speed is.
        for sens in [0.5, 1.0, 3.0] {
            for _ in 0..90 {
                step(&mut turn, 2.0, sens, on_map);
            }
            let at = step(&mut turn, 2.0, sens, on_map);
            assert!((map((at, 0.0))[0] - 250.0 / 1800.0).abs() < 0.002, "{sens}: {at}");
        }
        for _ in 0..40 {
            step(&mut turn, 40.0, 1.0, on_map);
        }
        assert!(turn.open[0] > 100.0);
        assert_eq!(step(&mut turn, 0.0, 1.0, foot), 0.0);
        assert_eq!((turn.open, turn.map), ([0.0; 2], false));
    }
}
