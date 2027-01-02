use super::stats::{Effect, GPU, METRICS, Sure, Turn, compare, percent};
use super::times::{Book, Note, Pipes};
use super::*;
use crate::queue_overlap::{BUFFER, Lane, Row, node};

const FRAME: u64 = 25 * MS;

fn world() -> Facts {
    Facts { took: FRAME, upscaled: true, draws: 3000, rays: true, updates: 12, ..Facts::default() }
}

/// Numbers that look random, 0 to 1.
struct Random(u64);
impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) as f64 / u64::MAX as f64
    }
    /// About normal, mean 0 and deviation 1.
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.next()).sum::<f64>() - 6.0
    }
}

// ---- Whose turn it is.

/// Runs a schedule over `seconds` of world: each turn's variant, when it began, and the frames of it that counted.
fn played(seed: u64, seconds: u64) -> Vec<(usize, u64, Vec<u64>)> {
    let mut s = Schedule::new(TIMING, seed);
    let mut turns: Vec<(usize, u64, Vec<u64>)> = Vec::new();
    let mut last = 0;
    for f in 1..=seconds * SECOND / FRAME {
        let now = f * FRAME;
        let step = s.present(now, FRAME, Judged::Counts);
        if let Some((turn, variant)) = step.counted {
            let t = turns.last_mut().unwrap();
            assert_eq!((turn, variant), (last, t.0), "a frame counts for its own turn");
            t.2.push(now);
        }
        if s.turn != last {
            last = s.turn;
            turns.push((step.variant, now, Vec::new()));
        }
    }
    turns
}

#[test]
fn every_round_holds_every_variant_and_ours_never_waits_long() {
    for seed in 1..200 {
        let turns = played(seed, 5 + 36 * 6 + 1);
        for round in turns.as_chunks::<ROUND>().0.iter().take(6) {
            let mut times = [0; VARIANTS.len()];
            round.iter().for_each(|t| times[t.0] += 1);
            assert_eq!(times, [3, 1, 1, 1, 1, 2]);
            assert!([0, 3, 6].iter().all(|&i| round[i].0 == OURS) && round.chunks(3).all(|c| c[1..].iter().filter(|t| t.0 == ALL).count() < 2));
        }
        assert!(turns.len() > 6 * ROUND - 1);
    }
    let order = |seed| played(seed, 80).iter().map(|t| t.0).collect::<Vec<_>>();
    assert_ne!(order(3), order(4), "shuffled");
}

#[test]
fn a_turn_lasts_four_seconds_and_its_first_second_does_not_count() {
    let turns = played(7, 60);
    assert_eq!(turns[0].1, 5 * SECOND + FRAME, "the world has to be there for five seconds");
    for pair in turns.windows(2) {
        assert_eq!(pair[1].1 - pair[0].1, 4 * SECOND);
        let (began, frames) = (pair[0].1, &pair[0].2);
        // Nothing of the frame lies within the first second.
        assert!(frames[0] - FRAME >= began + SECOND && *frames.last().unwrap() <= began + 4 * SECOND);
        assert_eq!(frames.len(), 120);
    }
}

#[test]
fn away_ends_a_turn_and_it_is_given_again() {
    let mut s = Schedule::new(TIMING, 9);
    let (mut now, mut step) = (0, None);
    let mut go = |s: &mut Schedule, ms: u64, judged: Judged| {
        let mut over = Vec::new();
        for _ in 0..ms * MS / FRAME {
            now += FRAME;
            let st = s.present(now, FRAME, judged);
            over.extend(st.over);
            step = Some(st);
        }
        (over, step.unwrap().variant)
    };
    go(&mut s, 5050, Judged::Counts);
    let (_, second) = go(&mut s, 4000, Judged::Counts);
    assert_ne!(second, OURS);
    let (over, now_ours) = go(&mut s, 600, Judged::Away(Why::NoWorld));
    assert_eq!((over, now_ours), (vec![Over { turn: 2, good: false }], OURS), "a menu: ours");
    let (over, v) = go(&mut s, 1900, Judged::Counts);
    assert_eq!((over, v), (vec![], OURS), "the world has to be there for two seconds");
    assert_eq!(go(&mut s, 200, Judged::Counts).1, second, "the same variant again");
    // A turn of which hardly a frame counts is given again too, right away.
    let (over, v) = go(&mut s, 4000, Judged::Left(Why::Skips));
    assert_eq!((over, v), (vec![Over { turn: 3, good: false }], second));
    let (over, v) = go(&mut s, 4000, Judged::Counts);
    assert!(over == [Over { turn: 4, good: true }] && v != second);
    // A flicker of the sign is no break.
    for _ in 0..8 {
        assert_eq!(go(&mut s, 250, Judged::Away(Why::Film)).0.len(), 0);
        go(&mut s, 250, Judged::Counts);
    }
}

// ---- Which frames count.

fn judged(facts: impl Fn(u64) -> Facts, frames: u64) -> Judged {
    let mut j = Judge::default();
    for f in 0..200 {
        j.judge(f * FRAME, &world());
    }
    (200..200 + frames).map(|f| j.judge(f * FRAME, &facts(f - 200))).last().unwrap()
}

#[test]
fn menus_films_pauses_and_compiling_do_not_count() {
    assert_eq!(judged(|_| world(), 1), Judged::Counts);
    // An upscale counted a frame late, then none: a menu.
    let menu = Facts { upscaled: false, ..world() };
    assert_eq!(judged(|f| if f % 2 == 0 { menu } else { world() }, 9), Judged::Counts);
    assert_eq!(judged(|_| menu, 4), Judged::Away(Why::NoWorld));
    assert_eq!(judged(|_| Facts { draws: 40, ..world() }, 4), Judged::Away(Why::NoWorld), "a loading screen");
    assert_eq!(judged(|_| Facts { film: true, ..world() }, 1), Judged::Away(Why::Film));
    let still = Facts { updates: 0, ..world() };
    assert_eq!(judged(|_| still, 30), Judged::Counts);
    assert_eq!(judged(|_| still, 70), Judged::Away(Why::Still), "a pause");
    assert_eq!(judged(|_| Facts { rays: false, ..still }, 70), Judged::Counts, "without rays nobody tells");
    assert_eq!(judged(|_| Facts { skipped: 2, ..world() }, 1), Judged::Counts);
    assert_eq!(judged(|_| Facts { skipped: 30, ..world() }, 1), Judged::Left(Why::Skips));
    assert_eq!(judged(|_| Facts { took: 4 * FRAME, ..world() }, 1), Judged::Left(Why::Long));
    assert_eq!(judged(|_| Facts { took: 600 * MS, ..world() }, 1), Judged::Away(Why::Long));
    // Pipelines being made; for long, they are made ahead, and only the frames count out in which one is missing.
    let making = Facts { making: 5, ..world() };
    assert_eq!(judged(|_| making, 100), Judged::Left(Why::Making));
    assert_eq!(judged(|_| making, 900), Judged::Counts);
    assert_eq!(judged(|f| Facts { skipped: 9 * u64::from(f % 100 == 0), ..making }, 900), Judged::Counts);
    assert_eq!(judged(|f| Facts { skipped: 9 * u64::from(f % 100 == 0), ..making }, 901), Judged::Left(Why::Skips));
    let mut j = Judge::default();
    assert_eq!(j.judge(0, &Facts { upscaled: false, updates: 0, ..world() }), Judged::Away(Why::NoWorld), "before the world");
}

// ---- The statistics.

/// Turns of a made-up scene that drifts, jumps now and then and is never calm; `effect`: what each variant saves.
fn scene(seed: u64, minutes: f64, effect: [f64; VARIANTS.len()]) -> Vec<Turn> {
    let mut r = Random(seed);
    let (mut base, mut way, phase) = (28.0, 0.0, r.next() * 6.0);
    let mut turns = Vec::new();
    for (variant, began, frames) in played(seed + 1, 5 + (minutes * 60.0) as u64 + 1) {
        way = 0.7 * way + 0.5 * r.normal();
        base = (base + way).clamp(20.0, 42.0);
        if r.next() < 0.05 {
            base = 20.0 + 22.0 * r.next();
        }
        if frames.len() < 100 {
            continue;
        }
        let at = began as f64 / 1e9 + 2.5;
        let gpu = base + 2.0 * (at / 20.0 + phase).sin() + 0.4 * r.normal() - effect[variant];
        turns.push(Turn { variant, at, frames: frames.len() as u32, mean: [gpu; METRICS] });
    }
    turns
}

#[test]
fn a_true_effect_of_two_ms_is_found_in_a_scene_that_drifts() {
    let (mut found, mut covered, mut off) = (0, 0, 0.0);
    const RUNS: u64 = 300;
    for seed in 0..RUNS {
        let turns = scene(seed * 7919, 5.0, [0.0, 2.0, 0.0, 0.0, 0.0, 2.0]);
        let e = compare(&turns, ALL, GPU);
        found += u64::from(e.sure(ALL) == Sure::Costs);
        covered += u64::from((e.cost - 2.0).abs() <= e.half);
        off += (e.cost - 2.0) / RUNS as f64;
        assert!(compare(&turns, 1, GPU).sure(1) != Sure::Saves, "seed {seed}");
    }
    println!("2 ms, 5 minutes, 2 turns a round: found sure in {found} of {RUNS}, in its range in {covered}, {off:+.3} ms off on average");
    assert!(found * 100 >= RUNS * 70 && covered * 100 >= RUNS * 88 && off.abs() < 0.15);
}

#[test]
fn ten_ms_are_found_within_three_minutes() {
    const RUNS: u64 = 300;
    let found = |v: usize, minutes: f64| {
        (0..RUNS).filter(|seed| compare(&scene(seed * 7919, minutes, [0.0, 7.0, 0.0, 0.0, 0.0, 10.0]), v, GPU).sure(v) == Sure::Costs).count() as u64
    };
    let (all, one, later) = (found(ALL, 3.0), found(1, 3.0), found(1, 5.0));
    println!("10 ms together after 3 minutes: {all} of {RUNS}; 7 ms of one after 3: {one}, after 5: {later}");
    assert!(all * 100 >= RUNS * 97 && one * 100 >= RUNS * 80 && later * 100 >= RUNS * 95);
}

/// Looked at every ten seconds, as the file is.
#[test]
fn no_effect_is_claimed_where_there_is_none() {
    const RUNS: u64 = 300;
    let mut claimed = 0;
    let mut little = 0;
    for seed in 0..RUNS {
        let turns = scene(seed * 104_729, 5.0, [0.0; VARIANTS.len()]);
        for v in 1..=ALL {
            let looks: Vec<Sure> = (1..=turns.len()).map(|n| compare(&turns[..n], v, GPU).sure(v)).collect();
            claimed += u64::from(matches!(looks.last(), Some(Sure::Costs | Sure::Saves)));
            little += u64::from(looks.last() == Some(&Sure::Little));
        }
    }
    let all = RUNS * ALL as u64;
    println!("no effect: claimed at the end in {claimed} of {all}, 'less than 1 ms' in {little}");
    assert!(claimed * 100 <= all * 3, "{claimed} of {all}");
}

#[test]
fn a_scene_that_jumped_is_left_out_and_few_turns_are_never_sure() {
    let turn = |variant, at: f64, gpu: f64| Turn { variant, at, frames: 100, mean: [gpu; METRICS] };
    let jump = [turn(OURS, 0.0, 20.0), turn(1, 4.0, 15.0), turn(OURS, 8.0, 40.0), turn(1, 12.0, 30.0), turn(OURS, 16.0, 42.0), turn(1, 100.0, 9.0)];
    let e = compare(&jump, 1, GPU);
    assert_eq!((e.n, e.left), (1, 1), "the last has no ours behind it");
    assert!((e.cost - 11.0).abs() < 1e-9 && matches!(e.sure(1), Sure::NotYet(_)));
    assert_eq!(compare(&[], 1, GPU), Effect { half: f64::INFINITY, wide: f64::INFINITY, ..Effect::default() });
    let three: Vec<Turn> = (0..7).map(|i| turn(i % 2, 4.0 * i as f64, if i % 2 == 0 { 20.0 } else { 10.0 })).collect();
    assert_eq!(compare(&three, 1, GPU).n, 3);
    assert!(matches!(compare(&three, 1, GPU).sure(1), Sure::NotYet(_)));
}

#[test]
fn the_percentage_reaches_a_hundred_in_time() {
    assert_eq!(percent(&[]), 0);
    for seed in 0..100 {
        let at = |minutes| percent(&scene(seed * 31, minutes, [0.0, 6.0, 1.0, 0.0, 0.0, 7.0]));
        assert!(at(1.0) < 100 && at(5.6) >= 90, "{seed}: {} {}", at(1.0), at(5.6));
        assert_eq!(at(6.5), 100, "{seed}");
    }
}

// ---- Times.

fn row(submission: u32, encoder: u32, kind: u32, ms: (u64, u64), node: u32, ops: u32, pipe: u32) -> Row {
    Row { start: ms.0 * MS, end: ms.1 * MS, submission, encoder, node, kind, ops, pipe }
}

#[test]
fn times_go_to_the_turn_of_their_frame_each_moment_once() {
    let (graphics, compute) = (node(1, Lane::Graphics), node(2, Lane::Compute));
    let mut b = Book::default();
    let counted = Some((3, OURS));
    for f in 1..=3u64 {
        let (id, t) = (f as u32, 100 * f);
        b.note(Note::Sent { id, frame: f });
        b.note(Note::Frame { frame: f, at: 100 * f * MS, took: 30 * MS, counted: counted.filter(|_| f != 2) });
        b.rows(&[
            // A structure built beside a pass: what both take counts for the one that ends first.
            row(id, 10 * id, 3, (t, t + 4), graphics, 1, 1),
            row(id, 10 * id + 1, 1, (t + 2, t + 10), graphics, 5, 0),
            row(id, 10 * id + 2, 0, (t + 10, t + 16), graphics, 2, 2),
            row(id, 10 * id + 2, 0, (t + 10, t + 16), compute, 1, 3),
            row(id, 10 * id + 3, 2, (t + 16, t + 18), graphics, 1, 0),
            row(id, 0, BUFFER, (t, t + 20), 0, 1, 0),
        ]);
    }
    b.note(Note::Over { over: Over { turn: 3, good: true }, variant: OURS, cpu: 2.0 });
    assert!(b.close(350 * MS).is_empty(), "not for a while: submissions may still be told");
    let turns = b.close(1000 * MS);
    assert_eq!(turns.len(), 1);
    assert_eq!((turns[0].variant, turns[0].frames), (OURS, 2));
    let want = [20.0, 6.0, 6.0, 4.0, 2.0, 16.0, 2.0, 30.0, 60.0];
    assert!(turns[0].mean.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6), "{:?}", turns[0].mean);
    assert_eq!((b.pipes.frames, b.untimed), ([2, 0], 0));
}

#[test]
fn a_frame_without_all_its_times_does_not_count() {
    let mut b = Book::default();
    for f in 1..=3u64 {
        b.note(Note::Sent { id: f as u32, frame: f });
        b.note(Note::Frame { frame: f, at: f * 100 * MS, took: 30 * MS, counted: Some((1, 1)) });
    }
    b.note(Note::Failed(2));
    b.note(Note::Over { over: Over { turn: 1, good: true }, variant: 1, cpu: 1.0 });
    b.rows(&[row(1, 1, 0, (100, 105), 2, 1, 2), row(1, 0, BUFFER, (100, 105), 0, 1, 0)]);
    assert!(b.close(1000 * MS).is_empty(), "the third is waited for");
    let turns = b.close(3400 * MS);
    assert_eq!((turns[0].frames, turns[0].mean[GPU], b.untimed), (1, 5.0, 2));
    // A turn that is given again leaves nothing behind.
    b.note(Note::Over { over: Over { turn: 2, good: false }, variant: 1, cpu: 1.0 });
    assert!(b.close(3500 * MS).is_empty());
}

#[test]
fn an_encoder_with_several_programs_is_shared_out_by_what_they_take() {
    // Three programs of 0.02, 0.1 and 0.5 ms a dispatch, in encoders with other numbers of each every time.
    let (mut p, mut r) = (Pipes::default(), Random(5));
    let cost = [0.02, 0.1, 0.5];
    let mut truth = [0.0; 3];
    for _ in 0..20_000 {
        let n: [u32; 3] = std::array::from_fn(|_| (r.next() * 8.0) as u32);
        let shares: Vec<(u32, u32)> = (0..3).filter(|&i| n[i as usize] > 0).map(|i| (i + 2, n[i as usize])).collect();
        let took: f64 = (0..3).map(|i| f64::from(n[i]) * cost[i]).sum();
        (0..3).for_each(|i| truth[i] += f64::from(n[i]) * cost[i]);
        p.encoder_for_test(took, &shares);
    }
    for (i, want) in truth.iter().enumerate() {
        let got = p.pipe[i + 2].ms[0];
        assert!((got / want - 1.0).abs() < 0.15, "program {i}: {got} of {want}");
    }
    assert!((p.pipe.iter().map(|p| p.ms[0]).sum::<f64>() / truth.iter().sum::<f64>() - 1.0).abs() < 1e-9);
}

// ---- The file.

fn input<'a>(turns: &'a [Turn], pipes: &'a Pipes, earlier: &'a str) -> report::Input<'a> {
    report::Input { about: "Apple M5 Pro, macOS 27.3, Hayt 0.5.0 (12345678)", now: 300.0, turns, pipes, percent: percent(turns), counted: 9000, left: [120, 0, 0, 14, 60, 3], untimed: 2, again: 1, earlier }
}

#[test]
fn the_file_says_in_words_what_costs_and_stays_small() {
    let mut pipes = Pipes::default();
    for n in 0..60u32 {
        pipes.encoder_for_test(1.0 + f64::from(n) / 10.0, &[(n, 1)]);
    }
    pipes.frames = [1, 1];
    let turns = scene(11, 5.5, [0.0, 7.0, 2.5, 0.0, 0.0, 10.0]);
    let text = report::file(&input(&turns, &pipes, ""));
    println!("{text}");
    assert!(text.is_ascii() && text.starts_with("WHAT MAKES OURS SLOWER THAN MAIN - "));
    assert!(text.contains("1. A barrier at every change of compute program:\n   COSTS ") && text.contains(" ms (") && text.contains("Sure."));
    assert!(text.contains("SO: The cause is among these"), "{text}");
    assert!(text.lines().all(|l| l.len() <= 110), "{:?}", text.lines().find(|l| l.len() > 110));
    assert_eq!(text.lines().filter(|l| l.trim_start().starts_with('#')).count(), 30);
    // Nothing that can be told by: no bridge numbers of pipelines, no hashes.
    assert!(!text.to_lowercase().contains("hash") && !text.contains("0x"));
    let none = scene(12, 5.5, [0.0, 0.3, 0.0, 0.0, 0.0, 0.5]);
    assert!(report::file(&input(&none, &pipes, "")).contains("These are not the whole cause"));
    assert!(report::file(&input(&[], &Pipes::default(), "")).contains("Too early to say"));
    // An hour, above another hour.
    let long = scene(13, 60.0, [0.0; VARIANTS.len()]);
    let first = report::file(&input(&long, &pipes, ""));
    let second = report::file(&input(&long, &pipes, report::earlier(&first)));
    let third = report::file(&input(&long, &pipes, report::earlier(&second)));
    println!("an hour: {} bytes, with an earlier one {}", first.len(), second.len());
    assert!(second.len() < 150 * 1024 && third.len() == second.len() && third.matches("AN EARLIER RUN").count() == 1);
}
