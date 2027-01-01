//! The stubs run as in the title: x86 code in memory laid out as its image,
//! entered from a made-up interpreter that jumps through a table as the
//! title's does and unscrambles operands the same way, with a made-up key. On
//! an ARM64EC build this is x86 code under the emulator, as in a launch.

#![cfg(windows)]

use std::sync::atomic::{AtomicBool, Ordering};

use super::super::{CODE_FACTOR, Form, Rule, TimeRow, code_bytes};
use super::*;
use crate::title_guards::testing::Image;

const KEY: [u8; 8] = [0x5A, 0x11, 0xC3, 0x07, 0x92, 0x3B, 0x6D, 0xE4];
const FACTOR: u8 = 0x0B;
/// Where the test keeps what the made-up interpreter reads.
const DATA: usize = 0x100_0000;
const FACTOR_AT: usize = DATA;
const KEY_AT: usize = DATA + 0x10;
const LOW_AT: usize = DATA + 0x20;
/// The made-up interpreter's parts.
const ENTER: usize = 0x200_0000;
const DISPATCH: usize = 0x200_0200;
const AFTER_3: usize = 0x200_0400;
const AFTER_6: usize = 0x200_0500;
const LEAVE: usize = 0x200_0600;
const PUSH_OBJECT: usize = 0x200_0700;
const RUN_UPDATE: usize = UPDATE_CALL.0 - 4;

/// Codes of the made-up interpreter's own.
const DONE: u16 = 1;
const OBJECT: u16 = 2;

/// `jmp [rip]; address`.
fn go(code: &[u8], to: usize) -> Vec<u8> {
    let mut code = code.to_vec();
    super::super::leave(&mut code, to);
    code
}

/// `mov rax, address`.
fn load(address: usize) -> Vec<u8> {
    [&[0x48, 0xB8][..], &(address as u64).to_le_bytes()].concat()
}

/// A displacement of an instruction of `len` bytes at `at` that names `to`.
fn by(at: usize, len: usize, to: usize) -> [u8; 4] {
    i32::try_from(to as i64 - (at + len) as i64)
        .expect("near")
        .to_le_bytes()
}

/// The places [`install`] compares, as the made-up title has them.
fn lay_out() -> Image {
    let image = Image::new(&[]);
    let base = image.base;
    image.write(UPDATE_CALL.0, &UPDATE_CALL.1);
    image.write(STEP_LOAD.0, &STEP_LOAD.1);
    for (at, bytes) in CODE_MULTIPLY {
        image.write(at, &bytes);
    }
    for (at, start, to) in [
        (FACTOR_LOAD.0, &FACTOR_LOAD.1[..], FACTOR_AT),
        (KEY_XOR.0, &KEY_XOR.1[..], KEY_AT),
        (LOW_BYTES.0, &LOW_BYTES.1[..], LOW_AT),
    ] {
        image.write(at, &[start, &by(at, start.len() + 4, to)].concat());
    }
    for at in TABLE_LOADS {
        image.write(at, &[&LEA_R12[..], &by(at, 7, TABLE)].concat());
    }
    image.write(FACTOR_AT, &[FACTOR, 0]);
    image.write(KEY_AT, &KEY);
    image.write(LOW_AT, &[0, 2, 4, 6, 8, 10, 12, 14]);
    // The first load of the table is the one the made-up interpreter runs.
    image.write(TABLE_LOADS[0] + 7, &go(&[], base + DISPATCH));

    // push rbp, rbx, rsi, rdi, r12 to r15; sub rsp, 88h; keep xmm6
    let mut enter = vec![
        0x55, 0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x81, 0xEC,
        0x88, 0, 0, 0, 0x0F, 0x11, 0x74, 0x24, 0x60,
        // [rsp+48h] = the stack's end (rdx); [rsp+50h] = out (r8); rdi = the object (r9)
        0x48, 0x89, 0x54, 0x24, 0x48, 0x4C, 0x89, 0x44, 0x24, 0x50, 0x4C, 0x89, 0xCF,
        // lea r13, [rsp+48h]; lea rsi, [rcx+2]
        0x4C, 0x8D, 0x6C, 0x24, 0x48, 0x48, 0x8D, 0x71, 0x02,
        // mov rbp, 1111..; mov r14, 2222..
        0x48, 0xBD, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x49, 0xBE, 0x22, 0x22, 0x22,
        0x22, 0x22, 0x22, 0x22, 0x22,
    ];
    // xmm6 = the factor in each word, as the title keeps it.
    enter.extend(load(usize::from(FACTOR) * 0x0001_0001_0001_0001));
    enter.extend([0x66, 0x48, 0x0F, 0x6E, 0xF0, 0x66, 0x0F, 0x6C, 0xF6]);
    image.write(ENTER, &go(&enter, base + TABLE_LOADS[0]));

    // movq xmm0, [rsi]; pxor with the key; pmovzxbw; pmullw xmm6; the low
    // bytes; into [rsp+30h]; then the code, and jmp [r12+rbx*8]
    let mut dispatch = vec![0xF3, 0x0F, 0x7E, 0x06];
    dispatch.extend(load(base + KEY_AT));
    dispatch.extend([
        0xF3, 0x0F, 0x7E, 0x08, 0x66, 0x0F, 0xEF, 0xC1, 0x66, 0x0F, 0x38, 0x30, 0xC0,
    ]);
    dispatch.extend([0x66, 0x0F, 0xD5, 0xC6]);
    dispatch.extend(load(base + LOW_AT));
    dispatch.extend([
        0xF3, 0x0F, 0x6F, 0x08, 0x66, 0x0F, 0x38, 0x00, 0xC1, 0x66, 0x0F, 0xD6, 0x44, 0x24, 0x30,
    ]);
    dispatch.extend([
        0x0F, 0xB7, 0x46, 0xFE, 0x69, 0xC0, 0x15, 0x33, 0, 0, 0x0F, 0xB7, 0xD8, 0x41, 0xFF, 0x24,
        0xDC,
    ]);
    image.write(DISPATCH, &dispatch);
    image.write(AFTER_3, &go(&[0x48, 0x83, 0xC6, 0x03], base + DISPATCH));
    image.write(AFTER_6, &go(&[0x48, 0x83, 0xC6, 0x06], base + DISPATCH));
    // Where the stubs go on: the title's instruction there, then ours.
    // A near jump here: the load of the key lies 15 bytes on.
    image.write(
        NEXT_OF_3.0,
        &[&NEXT_OF_3.1[..], &[0xE9], &by(NEXT_OF_3.0 + 5, 5, AFTER_3)].concat(),
    );
    image.write(NEXT_OF_6.0, &go(&NEXT_OF_6.1, base + AFTER_6));

    // out = the stack's end, rsi, rbp, rdi, r14, r12; then back
    image.write(
        LEAVE,
        &[
            0x48, 0x8B, 0x44, 0x24, 0x50, 0x48, 0x8B, 0x4C, 0x24, 0x48, 0x48, 0x89, 0x08, 0x48,
            0x89, 0x70, 0x08, 0x48, 0x89, 0x68, 0x10, 0x48, 0x89, 0x78, 0x18, 0x4C, 0x89, 0x70,
            0x20, 0x4C, 0x89, 0x60, 0x28, 0x0F, 0x10, 0x74, 0x24, 0x60, 0x48, 0x81, 0xC4, 0x88, 0,
            0, 0, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0x5D, 0xC3,
        ],
    );
    // Puts the object (rdi) on the stack.
    let push = [
        0x49, 0x8B, 0x4D, 0x00, 0x48, 0x89, 0x39, 0x49, 0x83, 0x45, 0x00, 0x08,
    ];
    image.write(PUSH_OBJECT, &go(&push, base + AFTER_3));
    // The title's three handlers: their compared bytes, then the rest.
    let [byte, word, field] = TITLE_HANDLERS;
    image.write(
        byte.0,
        &[
            byte.1,
            &go(&[0x49, 0x83, 0x45, 0x00, 0x08], base + NEXT_OF_3.0),
        ]
        .concat(),
    );
    image.write(word.0, &[word.1, &go(&[], base + NEXT_OF_6.0)].concat());
    // mov ecx, [rcx+rdx+8]; mov [rax-8], ecx
    image.write(
        field.0,
        &[
            field.1,
            &go(
                &[0x8B, 0x4C, 0x11, 0x08, 0x89, 0x48, 0xF8],
                base + NEXT_OF_3.0,
            ),
        ]
        .concat(),
    );

    let mut table = vec![0u8; CODES * 8];
    let mut handler = |code: u16, at: usize| {
        table[usize::from(code) * 8..][..8].copy_from_slice(&((base + at) as u64).to_le_bytes());
    };
    for (code, (at, _)) in TITLE_CODES.into_iter().zip(TITLE_HANDLERS) {
        handler(code, at);
    }
    handler(DONE, LEAVE);
    handler(OBJECT, PUSH_OBJECT);
    image.write(TABLE, &table);

    // sub rsp, 28h; the call; add rsp, 28h; ret; and an update that answers
    // its flag.
    image.write(RUN_UPDATE, &[0x48, 0x83, 0xEC, 0x28]);
    image.write(UPDATE_CALL.0 + 5, &[0x48, 0x83, 0xC4, 0x28, 0xC3]);
    image.write(UPDATE, &[0x48, 0x89, 0xC8, 0xC3]);
    image.write(STEP, &(1.0f32 / 30.0).to_le_bytes());
    image
}

/// An instruction: `code` and `operand`, scrambled.
fn instruction(code: u16, operand: &[u8]) -> Vec<u8> {
    let scrambled = operand.iter().enumerate().map(|(i, &byte)| {
        (0..=255u8)
            .find(|&b| (b ^ KEY[i]).wrapping_mul(FACTOR) == byte)
            .expect("an odd factor")
    });
    code_bytes(code).into_iter().chain(scrambled).collect()
}

/// A byte, a word, and a share and a step of the object's numbers.
fn program() -> Vec<u8> {
    [
        instruction(45, &[10]),
        instruction(46, &0.002f32.to_le_bytes()),
        instruction(OBJECT, &[0]),
        instruction(60, &[0]),
        instruction(OBJECT, &[0]),
        instruction(60, &[4]),
        instruction(DONE, &[0]),
    ]
    .concat()
}

const PROGRAM: u32 = 0x0BAD_F00D;
const ROW: TimeRow = TimeRow {
    program: PROGRAM,
    code_len: 24,
    edits: &[
        (0, Form::Byte, Rule::Count),
        (3, Form::Word, Rule::Step),
        (12, Form::Field, Rule::Share),
        (18, Form::Field, Rule::Step),
    ],
};

type Enter = extern "system" fn(*const u8, *mut u64, *mut u64, *const f32) -> u64;

/// Runs `code` in the made-up interpreter: the four values it put on the stack.
fn play(image: &Image, code: &[u8]) -> [u32; 4] {
    // Room for the operand of the last instruction to be read eight at a time.
    let mut padded = code.to_vec();
    padded.resize(code.len() + 16, 0);
    let mut object = [0f32; 8];
    (object[2], object[3]) = (0.1, 5.0);
    let (mut stack, mut out) = ([u64::MAX; 8], [0u64; 6]);
    // SAFETY: the code written by `lay_out`, for this signature.
    let enter: Enter = unsafe { std::mem::transmute(image.base + ENTER) };
    enter(
        padded.as_ptr(),
        stack.as_mut_ptr(),
        out.as_mut_ptr(),
        object.as_ptr(),
    );
    let table_load = image.base + TABLE_LOADS[0];
    // Four values on the stack, the program walked to its end, and the
    // registers the interpreter keeps as it had them.
    assert_eq!(out[0], stack.as_ptr() as u64 + 32, "the stack's end");
    assert_eq!(
        out[1],
        padded.as_ptr() as u64 + code.len() as u64 - 1,
        "the place in the program"
    );
    assert_eq!(
        (out[2], out[4]),
        (0x1111_1111_1111_1111, 0x2222_2222_2222_2222)
    );
    assert_eq!(out[3], object.as_ptr() as u64);
    // SAFETY: the load the interpreter ran, in the test's image.
    let by = unsafe { ((table_load + 3) as *const i32).read_unaligned() };
    assert_eq!(
        out[5],
        (table_load as i64 + 7 + i64::from(by)) as u64,
        "the table"
    );
    std::array::from_fn(|i| stack[i] as u32)
}

fn expected(byte: u32, step: f32, share: f32, field_step: f32) -> [u32; 4] {
    [byte, step.to_bits(), share.to_bits(), field_step.to_bits()]
}

#[test]
fn the_stubs_run_in_the_interpreter_while_the_clock_ticks_and_programs_load() {
    assert_eq!(
        u16::from_le_bytes(code_bytes(OUR_CODES[0])).wrapping_mul(CODE_FACTOR),
        530
    );
    let image = lay_out();
    // Another build's byte anywhere leaves it out and moves no load.
    for at in [
        UPDATE_CALL.0,
        TABLE_LOADS[9] + 3,
        CODE_MULTIPLY[0].0,
        NEXT_OF_6.0,
        TITLE_HANDLERS[2].0,
        TABLE + 360,
    ] {
        // SAFETY: written by `lay_out`.
        let was = unsafe { ((image.base + at) as *const u8).read() };
        image.write(at, &[was ^ 1]);
        // SAFETY: the code of the test's own image, which nothing runs now.
        assert!(unsafe { install(image.title()) }.is_err(), "+{at:#x}");
        image.write(at, &[was]);
    }
    let mut plain = program();
    assert_eq!(
        super::super::mend(PROGRAM, &mut plain),
        None,
        "nothing before the stubs are in"
    );
    assert_eq!(play(&image, &plain), expected(10, 0.002, 0.1, 5.0));

    // SAFETY: as above.
    unsafe { install(image.title()) }.unwrap();
    assert_eq!(
        play(&image, &plain),
        expected(10, 0.002, 0.1, 5.0),
        "the title's codes as before"
    );

    let timing = TIMING.get().expect("installed");
    let mut code = program();
    assert_eq!(timing.mend(&[ROW], PROGRAM, &mut code), Some(true));
    // SAFETY: the call written by `lay_out`, now of the hook.
    let tick: extern "system" fn(u64) -> u64 =
        unsafe { std::mem::transmute(image.base + RUN_UPDATE) };
    let frame = |fps: f32| {
        image.write(STEP, &(1.0 / fps).to_le_bytes());
        assert_eq!(tick(7), 7, "the title's update is called with its flag");
    };
    assert_eq!(
        play(&image, &code),
        expected(10, 0.002, 0.1, 5.0),
        "its own before a frame"
    );
    frame(30.0);
    assert_eq!(
        play(&image, &code),
        expected(10, 0.002, 0.1, 5.0),
        "30 frames a second"
    );
    for _ in 0..200 {
        frame(120.0);
    }
    let fast = play(&image, &code);
    assert_eq!(fast[0], 40);
    assert!((f32::from_bits(fast[1]) - 0.0005).abs() < 1e-7);
    assert!((f32::from_bits(fast[2]) - (1.0 - 0.9f32.powf(0.25))).abs() < 2e-4);
    assert!((f32::from_bits(fast[3]) - 1.25).abs() < 1e-5);

    // Threads run the program while the clock ticks and others load it.
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let runs: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    while !done.load(Ordering::Acquire) {
                        let mut again = program();
                        assert_eq!(timing.mend(&[ROW], PROGRAM, &mut again), Some(true));
                        assert_eq!(again, code, "a program loaded again is the same");
                        assert_eq!(timing.mend(&[ROW], PROGRAM, &mut again), Some(false));
                        let values = play(&image, &again);
                        assert!((10..=40).contains(&values[0]), "{values:?}");
                        assert!(
                            (0.0..=0.0021).contains(&f32::from_bits(values[1])),
                            "{values:?}"
                        );
                    }
                })
            })
            .collect();
        for i in 0..400 {
            frame(if i % 100 < 50 { 30.0 } else { 120.0 });
        }
        done.store(true, Ordering::Release);
        for run in runs {
            run.join().expect("a run");
        }
    });
}
