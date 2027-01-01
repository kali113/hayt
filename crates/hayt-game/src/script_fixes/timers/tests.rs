//! The clock as pure code, and made-up programs through a made-up
//! interpreter with made-up operand scrambling.

use std::sync::atomic::Ordering;

use super::*;

const CIPHER: Cipher = Cipher {
    key: [0x5A, 0x11, 0xC3, 0x07, 0, 0, 0, 0],
    factor: 0x0B,
};

/// A clock after `frames` frames of `fps` a second.
fn clock(fps: f64, frames: usize) -> Clock {
    let mut clock = Clock::new();
    run_at(&mut clock, fps, frames);
    clock
}

fn run_at(clock: &mut Clock, fps: f64, frames: usize) {
    for _ in 0..frames {
        clock.add((1.0 / fps) as f32);
    }
}

fn f(value: f32) -> u32 {
    value.to_bits()
}

#[test]
fn at_30_frames_a_second_every_rule_gives_the_scripts_own_number() {
    let mut clock = Clock::new();
    for i in 0..2000 {
        clock.add((1.0 / 30.0 * if i % 2 == 0 { 1.004 } else { 0.996 }) as f32);
        for k in [1, 10, 100, 500] {
            assert_eq!(Rule::Count.bits(k, k, &clock), k);
            assert_eq!(Rule::Mark.bits(k, k, &clock), k);
        }
        for (rule, k) in [
            (Rule::Step, 0.003),
            (Rule::Share, 0.1),
            (Rule::Power, 0.95),
            (Rule::Span, 6500.0),
        ] {
            assert_eq!(rule.bits(f(k), 0, &clock), f(k), "{rule:?}");
        }
    }
}

#[test]
fn a_wait_and_a_second_of_steps_take_as_long_at_every_rate() {
    for fps in [30.0, 40.0, 60.0, 90.0, 120.0] {
        let clock = clock(fps, 2000);
        let frames = Rule::Count.bits(30, 30, &clock);
        assert!(
            (f64::from(frames) / fps - 1.0).abs() <= 0.5 / fps + 1e-6,
            "{fps}: {frames}"
        );
        let (mut sum, mut way, mut left, mut span_way) = (0.0, 1.0f64, 1.0f64, 1.0f64);
        let value = |rule: Rule, own: f32| f64::from(f32::from_bits(rule.bits(f(own), 0, &clock)));
        for _ in 0..fps as u32 {
            sum += value(Rule::Step, 0.01);
            way *= 1.0 - value(Rule::Share, 0.1);
            left *= value(Rule::Power, 0.9);
            span_way *= 1.0 - 1.0 / value(Rule::Span, 1000.0);
        }
        assert!((sum - 0.3).abs() < 1e-4, "{fps}: {sum}");
        assert!((way - 0.9f64.powi(30)).abs() < 1e-5, "{fps}: {way}");
        assert!((left - 0.9f64.powi(30)).abs() < 1e-5, "{fps}: {left}");
        assert!(
            (span_way - 0.999f64.powi(30)).abs() < 1e-4,
            "{fps}: {span_way}"
        );
    }
}

#[test]
fn uneven_slow_and_changed_frames_are_counted_by_their_time() {
    // 20 ms and 10 ms in turn: 15 ms on average, a second is some 67 frames.
    let mut uneven = Clock::new();
    for i in 0..600 {
        uneven.add(if i % 2 == 0 { 0.02 } else { 0.01 });
    }
    let count = Rule::Count.bits(30, 30, &uneven);
    assert!((66..=68).contains(&count), "{count}");

    // One slow frame of half a second is half a second of the wait, not more
    // than that and not the end of it.
    let mut slow = clock(60.0, 600);
    slow.add(0.5);
    let with = Rule::Count.bits(30, 30, &slow);
    assert!((30..=32).contains(&with), "{with}");
    run_at(&mut slow, 60.0, 60);
    assert_eq!(Rule::Count.bits(30, 30, &slow), 60);

    // A new frame limit: the shares follow at once, a count as its time fills.
    let mut changed = clock(30.0, 600);
    run_at(&mut changed, 120.0, 30);
    assert!((changed.updates() - 0.25).abs() < 1e-6);
    let during = Rule::Count.bits(30, 30, &changed);
    assert!((45..=60).contains(&during), "{during}");
    run_at(&mut changed, 120.0, 200);
    assert_eq!(Rule::Count.bits(30, 30, &changed), 120);

    // A paused frame (no time) and nonsense leave the clock as it was.
    for nothing in [0.0, -1.0, f32::NAN, 3.0] {
        changed.add(nothing);
    }
    assert_eq!(Rule::Count.bits(30, 30, &changed), 120);
}

#[test]
fn a_mark_moves_only_by_more_than_an_eighth() {
    let clock = clock(60.0, 600);
    assert_eq!(Rule::Mark.bits(40, 72, &clock), 72);
    assert_eq!(Rule::Mark.bits(40, 40, &clock), 80);
}

/// An instruction: `code` and `operand`, scrambled as the made-up title does.
fn instruction(code: u16, operand: &[u8]) -> Vec<u8> {
    let scrambled = operand.iter().enumerate().map(|(i, &byte)| {
        (0..=255u8)
            .find(|&b| (b ^ CIPHER.key[i]).wrapping_mul(CIPHER.factor) == byte)
            .expect("an odd factor")
    });
    code_bytes(code).into_iter().chain(scrambled).collect()
}

/// Codes of the made-up interpreter's own, none of the others.
const WAIT: u16 = 1;
const HIT_IF_REACHED: u16 = 2;
const ADD_TO_METER: u16 = 3;

/// Runs `code` once in each of `frames` frames of `fps`: the frame of the first
/// hit (a counter of frames that has reached the top of the stack) and the
/// meter. The codes of the stubs do what the stubs do.
fn play(timing: &Timing, code: &[u8], fps: f64, frames: u32) -> (Option<u32>, f32) {
    // A number of a made-up object, at offset 0.
    let object = 0.1f32;
    let (mut hit, mut meter) = (None, 0.0f32);
    for counter in 1..=frames {
        timing.frame((1.0 / fps) as f32);
        let (mut at, mut top) = (0, 0u32);
        while at < code.len() {
            let number = u16::from_le_bytes([code[at], code[at + 1]]).wrapping_mul(CODE_FACTOR);
            let operand = |len: usize| timing.cipher.read(&code[at + 2..at + 2 + len]);
            let value =
                |len: usize| timing.values[(operand(len) & 255) as usize].load(Ordering::Relaxed);
            at += match number {
                45 => {
                    top = operand(1);
                    3
                }
                46 => {
                    top = operand(4);
                    6
                }
                530 => {
                    top = value(1);
                    3
                }
                531 => {
                    top = value(4);
                    6
                }
                60 => {
                    top = object.to_bits();
                    3
                }
                532 => {
                    let table = |i: usize| f32::from_bits(timing.fields[i].load(Ordering::Relaxed));
                    let fitted = if operand(1) & 1 == 1 {
                        object * table(1)
                    } else {
                        let part = (object * table(0)) as usize;
                        object * table(2 + 2 * part) + table(3 + 2 * part)
                    };
                    top = fitted.to_bits();
                    3
                }
                HIT_IF_REACHED => {
                    if counter >= top && hit.is_none() {
                        hit = Some(counter);
                    }
                    2
                }
                ADD_TO_METER => {
                    meter += f32::from_bits(top);
                    2
                }
                WAIT => break,
                other => panic!("no code {other}"),
            };
        }
    }
    (hit, meter)
}

const PROGRAM: u32 = 0x0BAD_F00D;

/// Waits ten updates, and adds 0.002 to a meter in every one.
fn program() -> Vec<u8> {
    [
        instruction(45, &[10]),
        instruction(HIT_IF_REACHED, &[]),
        instruction(46, &0.002f32.to_le_bytes()),
        instruction(ADD_TO_METER, &[]),
        instruction(WAIT, &[]),
    ]
    .concat()
}

const ROW: TimeRow = TimeRow {
    program: PROGRAM,
    code_len: 15,
    edits: &[(0, Form::Byte, Rule::Count), (5, Form::Word, Rule::Step)],
};

#[test]
fn a_made_up_script_runs_as_long_at_every_rate_as_at_30() {
    let code = program();
    assert_eq!(code.len(), 15);
    // As it is: right at 30, four times too fast at 120.
    assert_eq!(play(&Timing::new(CIPHER), &code, 30.0, 30).0, Some(10));
    let (hit, meter) = play(&Timing::new(CIPHER), &code, 120.0, 120);
    assert_eq!(hit, Some(10), "a twelfth of a second instead of a third");
    assert!(meter > 0.2, "four times as far in a second: {meter}");

    for fps in [30.0, 40.0, 60.0, 90.0, 120.0] {
        let timing = Timing::new(CIPHER);
        let mut mended = program();
        assert_eq!(timing.mend(&[ROW], PROGRAM, &mut mended), Some(true));
        // A second of frames before the program starts, as in play.
        for _ in 0..fps as u32 {
            timing.frame((1.0 / fps) as f32);
        }
        let (hit, meter) = play(&timing, &mended, fps, fps as u32);
        let hit = f64::from(hit.expect("the wait ends"));
        assert!(
            (hit / fps - 1.0 / 3.0).abs() <= 0.5 / fps + 1e-6,
            "{fps}: {hit}"
        );
        assert!((meter - 0.06).abs() < 1e-4, "{fps}: {meter}");
        if fps == 30.0 {
            assert_eq!(
                (hit, meter),
                (10.0, play(&Timing::new(CIPHER), &code, 30.0, 30).1)
            );
        }
    }
}

#[test]
fn a_number_of_an_object_is_fitted() {
    let share: &[(u32, Form, Rule)] = &[(0, Form::Field, Rule::Share)];
    let step: &[(u32, Form, Rule)] = &[(0, Form::Field, Rule::Step)];
    // 120 frames a second: a quarter of an update each.
    for (edits, expected) in [(share, 1.0 - 0.9f32.powf(0.25)), (step, 0.025)] {
        let timing = Timing::new(CIPHER);
        let mut code = [
            instruction(60, &[0]),
            instruction(ADD_TO_METER, &[]),
            instruction(WAIT, &[]),
        ]
        .concat();
        let row = TimeRow {
            program: PROGRAM,
            code_len: 7,
            edits,
        };
        assert_eq!(timing.mend(&[row], PROGRAM, &mut code), Some(true));
        let meter = play(&timing, &code, 120.0, 1).1;
        assert!((meter - expected).abs() < 2e-4, "{edits:?}: {meter}");
        assert_eq!(play(&timing, &code, 30.0, 1).1, 0.1);
    }
}

#[test]
fn another_program_is_left_alone_and_a_row_is_written_whole_or_not_at_all() {
    let timing = Timing::new(CIPHER);
    let mut code = program();
    assert_eq!(timing.mend(&[ROW], PROGRAM + 1, &mut code), None);
    let longer = TimeRow {
        code_len: 16,
        ..ROW
    };
    let elsewhere = TimeRow {
        edits: &[(0, Form::Byte, Rule::Count), (6, Form::Word, Rule::Step)],
        ..ROW
    };
    let past = TimeRow {
        edits: &[(13, Form::Byte, Rule::Count)],
        ..ROW
    };
    // The constant there is no count.
    let other_constant = TimeRow {
        edits: &[(5, Form::Word, Rule::Count)],
        ..ROW
    };
    for row in [longer, elsewhere, past, other_constant] {
        assert_eq!(
            timing.mend(&[row], PROGRAM, &mut code),
            Some(false),
            "{row:?}"
        );
    }
    assert_eq!(code, program());
    assert_eq!(timing.mend(&[ROW], PROGRAM, &mut code), Some(true));
    // Ours are not the title's code any more: a second time changes nothing.
    assert_eq!(timing.mend(&[ROW], PROGRAM, &mut code), Some(false));
}

#[test]
fn programs_loaded_at_once_share_their_slots() {
    let timing = Timing::new(CIPHER);
    let mended: Vec<Vec<u8>> = std::thread::scope(|scope| {
        let loads: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    let mut code = program();
                    assert_eq!(timing.mend(&[ROW], PROGRAM, &mut code), Some(true));
                    code
                })
            })
            .collect();
        loads
            .into_iter()
            .map(|load| load.join().expect("no panic"))
            .collect()
    });
    assert!(mended.windows(2).all(|two| two[0] == two[1]));
    assert_eq!(timing.state.lock().expect("not poisoned").0.len(), 2);
}

#[test]
fn the_codes_and_the_shipped_rows_are_well_formed() {
    assert_eq!(Form::Byte.signature(), [0xB9, 0x3E]);
    for code in TITLE_CODES.into_iter().chain(OUR_CODES) {
        assert_eq!(
            u16::from_le_bytes(code_bytes(code)).wrapping_mul(CODE_FACTOR),
            code
        );
    }
    for (i, row) in rows::ROWS.iter().enumerate() {
        assert!(
            rows::ROWS[..i]
                .iter()
                .all(|other| other.program != row.program),
            "{row:?}"
        );
        let mut end = 0;
        for &(at, form, rule) in row.edits {
            assert!(
                at >= end && at + 2 + form.operand_len() as u32 <= row.code_len,
                "{row:?}"
            );
            end = at + 2 + form.operand_len() as u32;
            match form {
                Form::Byte => assert!(matches!(rule, Rule::Count | Rule::Mark), "{row:?}"),
                Form::Field => assert!(matches!(rule, Rule::Share | Rule::Step), "{row:?}"),
                Form::Word => {}
            }
        }
    }
    let edits = rows::ROWS.iter().map(|row| row.edits.len()).sum::<usize>();
    assert_eq!((rows::ROWS.len(), edits), (45, 115));
}

#[test]
fn the_stubs_end_in_a_jump_to_where_they_are_told() {
    let next = 0x1122_3344_5566_7788usize;
    for stub in [
        load_stub(1, next, true),
        load_stub(1, next, false),
        field_stub(1, next),
    ] {
        assert_eq!(
            stub[stub.len() - 14..stub.len() - 8],
            [0xFF, 0x25, 0, 0, 0, 0]
        );
        assert_eq!(stub[stub.len() - 8..], (next as u64).to_le_bytes());
    }
}

/// No other group writes a byte of an instruction the clock reads its constant
/// from, and no two groups write the same byte.
#[test]
fn no_row_of_one_group_touches_an_instruction_of_another() {
    let mut spans: Vec<(u32, u32, u32, u32, usize)> = Vec::new();
    for (group, rows) in super::super::GROUPS.into_iter().enumerate() {
        for row in rows {
            spans.push((row.program, row.code_len, row.at, row.at + row.from.len() as u32, group));
        }
    }
    let clock = super::super::GROUPS.len();
    for row in rows::ROWS {
        for &(at, form, _) in row.edits {
            spans.push((row.program, row.code_len, at, at + 2 + form.operand_len() as u32, clock));
        }
    }
    spans.sort_unstable();
    for (i, a) in spans.iter().enumerate() {
        for b in spans[i + 1..].iter().take_while(|b| (b.0, b.1) == (a.0, a.1) && b.2 < a.3) {
            assert_eq!(a.4, b.4, "{:#010x}: groups {} and {} at {:#x}", a.0, a.4, b.4, b.2);
        }
    }
    // A program of two lengths would be two versions of it: none is.
    for two in spans.windows(2) {
        assert!(two[0].0 != two[1].0 || two[0].1 == two[1].1, "{:#010x}: two lengths", two[0].0);
    }
}
