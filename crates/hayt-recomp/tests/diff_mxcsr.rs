//! Differential tests for `ldmxcsr` / `stmxcsr`: flush-to-zero, denormals-are-zero and the rounding
//! control, scalar and packed, with denormal inputs and results. Same snippet ABI as `diff.rs`.
//! The sticky exception flags (bits 0-5) are not kept, so they are left out of what is read back.
#![cfg(target_os = "macos")]

mod common;

use common::difftest::*;
use common::*;
use iced_x86::code_asm::*;
use iced_x86::IcedError;

const FTZ: u32 = 0x8000;
const DAZ: u32 = 0x40;

/// The two operands of a case, from the inputs in `rcx` and `rdx`: as they come, as denormals, or
/// just above the smallest normal (so that results are denormal).
#[derive(Clone, Copy)]
enum Shape {
    Raw,
    Denormal,
    Tiny,
}

/// (and, or) for 64 bits of operand.
fn masks(shape: Shape, double: bool) -> (u64, u64) {
    match (shape, double) {
        (Shape::Raw, _) => (!0, 0),
        (Shape::Denormal, false) => (0x807f_ffff_807f_ffff, 0),
        (Shape::Tiny, false) => (0x80ff_ffff_80ff_ffff, 0x0080_0000_0080_0000),
        (Shape::Denormal, true) => (0x800f_ffff_ffff_ffff, 0),
        (Shape::Tiny, true) => (0x801f_ffff_ffff_ffff, 0x0010_0000_0000_0000),
    }
}

/// `xmm0 = (rcx, rdx)`, `xmm1 = (rdx, rcx)` shaped; `xmm1`'s second half is left raw.
fn operands(a: &mut CodeAssembler, shape: Shape, double: bool) -> Result<(), IcedError> {
    let (and, or) = masks(shape, double);
    for (x, lo, hi, both) in [(xmm0, rcx, rdx, true), (xmm1, rdx, rcx, false)] {
        for (reg, src, shaped) in [(x, lo, true), (xmm2, hi, both)] {
            a.mov(rax, src)?;
            if shaped {
                a.mov(r9, and)?;
                a.and(rax, r9)?;
                a.mov(r9, or)?;
                a.or(rax, r9)?;
            }
            a.movq(reg, rax)?;
        }
        a.punpcklqdq(x, xmm2)?;
    }
    Ok(())
}

type Op = fn(&mut CodeAssembler) -> Result<(), IcedError>;

const SINGLE: &[Op] = &[
    |a| a.addps(xmm3, xmm1),
    |a| a.subps(xmm3, xmm1),
    |a| a.mulps(xmm3, xmm1),
    |a| a.divps(xmm3, xmm1),
    |a| a.vsqrtps(xmm3, xmm0),
    |a| a.cmpps(xmm3, xmm1, 0),
    |a| a.cmpps(xmm3, xmm1, 1),
    |a| a.addss(xmm3, xmm1),
    |a| a.mulss(xmm3, xmm1),
    |a| a.divss(xmm3, xmm1),
    |a| a.sqrtss(xmm3, xmm0),
    |a| a.vfmadd231ps(xmm3, xmm0, xmm1),
    |a| a.vfmadd213ss(xmm3, xmm1, xmm0),
];

/// The table approximations, which the translator computes with float arithmetic.
const APPROXIMATE: &[Op] = &[|a| a.vrcpps(xmm3, xmm0), |a| a.vrsqrtps(xmm3, xmm0)];

const DOUBLE: &[Op] = &[
    |a| a.addpd(xmm3, xmm1),
    |a| a.subpd(xmm3, xmm1),
    |a| a.mulpd(xmm3, xmm1),
    |a| a.divpd(xmm3, xmm1),
    |a| a.vsqrtpd(xmm3, xmm0),
    |a| a.cmppd(xmm3, xmm1, 1),
    |a| a.addsd(xmm3, xmm1),
    |a| a.mulsd(xmm3, xmm1),
    |a| a.divsd(xmm3, xmm1),
    |a| a.sqrtsd(xmm3, xmm0),
    |a| a.vfmadd231pd(xmm3, xmm0, xmm1),
    |a| a.vfmadd213sd(xmm3, xmm1, xmm0),
];

/// Apart, and not run with denormals-are-zero: there x86 returns zero for a denormal operand picked,
/// and the lifted compare-and-select returns it as it is (every later operation reads it as zero).
const MINMAX_SINGLE: &[Op] = &[|a| a.minps(xmm3, xmm1), |a| a.maxps(xmm3, xmm1)];
const MINMAX_DOUBLE: &[Op] = &[|a| a.minpd(xmm3, xmm1), |a| a.maxpd(xmm3, xmm1)];

/// Conversions and roundings, which follow the rounding control (or name their own).
const CONVERT: &[Op] = &[
    |a| a.cvtps2dq(xmm3, xmm0),
    |a| a.cvttps2dq(xmm3, xmm0),
    |a| a.cvtdq2ps(xmm3, xmm0),
    |a| a.vcvtpd2ps(xmm3, xmm0),
    |a| a.cvtps2pd(xmm3, xmm0),
    |a| a.vcvtpd2dq(xmm3, xmm0),
    |a| a.cvtsd2ss(xmm3, xmm0),
    |a| a.cvtss2sd(xmm3, xmm0),
    |a| a.vroundps(xmm3, xmm0, 4),
    |a| a.vroundpd(xmm3, xmm0, 4),
    |a| a.vroundss(xmm3, xmm3, xmm0, 12),
    |a| a.vroundps(xmm3, xmm0, 0),
    |a| {
        a.vcvtss2si(rax, xmm0)?;
        a.movq(xmm3, rax)
    },
    |a| {
        a.vcvtsd2si(rax, xmm0)?;
        a.movq(xmm3, rax)
    },
    |a| a.vcvtsi2ss(xmm3, xmm3, rcx),
    |a| a.vcvtps2ph(xmm3, xmm0, 0),
    |a| a.vcvtps2ph(xmm3, xmm0, 1),
    |a| a.vcvtps2ph(xmm3, xmm0, 4),
    |a| a.vcvtph2ps(xmm3, xmm0),
    |a| a.vroundps(xmm3, xmm0, 8),
];

fn snippet(a: &mut CodeAssembler, mode: u32, shape: Shape, double: bool, ops: &'static [Op]) -> Result<(), IcedError> {
    operands(a, shape, double)?;
    a.sub(rsp, 8)?;
    a.mov(dword_ptr(rsp), mode)?;
    a.ldmxcsr(dword_ptr(rsp))?;
    for (k, op) in ops.iter().enumerate() {
        a.movaps(xmm3, xmm0)?;
        op(a)?;
        a.movups(xmmword_ptr(r8 + 16 + 16 * k as i32), xmm3)?;
    }
    a.stmxcsr(dword_ptr(rsp))?;
    a.mov(eax, dword_ptr(rsp))?;
    a.and(eax, !0x3f_u32 as i32)?;
    a.mov(qword_ptr(r8 + 8), rax)?;
    a.mov(dword_ptr(rsp), 0x1f80)?;
    a.vldmxcsr(dword_ptr(rsp))?;
    a.add(rsp, 8)?;
    a.ret()
}

fn modes(flush: u32) -> Vec<Case> {
    let mut v = vec![];
    for round in 0..4 {
        let mode = 0x1f80 | flush | round << 13;
        for (shape_name, shape) in [("raw", Shape::Raw), ("denormal", Shape::Denormal), ("tiny", Shape::Tiny)] {
            for (name, ops, double, kind) in [
                ("single", SINGLE, false, Kind::Fl),
                ("approximate", APPROXIMATE, false, Kind::Fl),
                ("double", DOUBLE, true, Kind::Db),
                ("convert_single", CONVERT, false, Kind::Fl),
                ("convert_double", CONVERT, true, Kind::Db),
            ] {
                v.push(case("mxcsr", format!("{name}_{shape_name}_{mode:x}"), kind, move |a, _| snippet(a, mode, shape, double, ops)));
            }
            if flush & DAZ == 0 {
                for (name, ops, double, kind) in
                    [("minmax_single", MINMAX_SINGLE, false, Kind::Fl), ("minmax_double", MINMAX_DOUBLE, true, Kind::Db)]
                {
                    v.push(case("mxcsr", format!("{name}_{shape_name}_{mode:x}"), kind, move |a, _| snippet(a, mode, shape, double, ops)));
                }
            }
        }
    }
    v
}

fn check(label: &str, flush: u32) {
    if !have_tools() {
        eprintln!("skipped: needs Rosetta 2 and clang");
        return;
    }
    run_cases(label, modes(flush), 0);
    translated(label, modes(flush));
}

/// The same snippets through the run-time translator, against what x86 gave (`run_cases` has just
/// written the driver's sources and run them).
fn translated(label: &str, cases: Vec<Case>) {
    let (dir, spans) = prepare(label, &cases, 0);
    let (x86, _) = run_both(&dir, "driver.c", "unit.c", &["image.bin"]);
    let lib = dir.join("rt.dylib");
    let built = std::process::Command::new("clang")
        .args(hayt_recomp::native_cflags())
        .args(["-shared", "-DRT_MULTI", "-Wno-unused", "-I"])
        .arg(&dir)
        .arg(dir.join("rt_host.c"))
        .arg("-o")
        .arg(&lib)
        .status()
        .unwrap();
    assert!(built.success(), "the runtime alone");
    host::load(&lib);
    let (blob, _) = assemble(&cases);
    let code = host::map(blob);
    let rva: std::collections::HashMap<&str, u32> = cases.iter().map(|c| c.name.as_str()).zip(spans.iter().map(|s| s.0)).collect();
    let mut lines = 0;
    for line in x86.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        let hex = |s: &str| u64::from_str_radix(s, 16).unwrap();
        let got = host::call(code + u64::from(rva[t[2]]), hex(t[0]), hex(t[1]));
        let want: Vec<u64> = t[3..35].iter().map(|s| hex(s)).collect();
        // The translator runs without FPCR.AH here (in the runtime `rt_guest_mode` sets it), where FZ judges a
        // result tiny before rounding and x86 after: with both switches, and only there, it may give zero where x86 rounds
        // up to the smallest normal.
        let both = u32::from_str_radix(t[2].rsplit('_').next().unwrap(), 16).unwrap() & (FTZ | DAZ) == FTZ | DAZ;
        let same = got.iter().zip(&want).all(|(&g, &w)| {
            let zeroed = |bits: u32, g: u64, w: u64| {
                let sign = 1u64 << (bits - 1);
                let normal = if bits == 64 { 1u64 << 52 } else { 1 << 23 };
                g == w || (both && w & !sign == normal && g == w & sign)
            };
            zeroed(64, g, w) || (zeroed(32, g & 0xffff_ffff, w & 0xffff_ffff) && zeroed(32, g >> 32, w >> 32))
        });
        assert!(same, "{}: a={} b={}\n got {got:x?}\nwant {want:x?}", t[2], t[0], t[1]);
        lines += 1;
    }
    assert_eq!(lines, 300 * cases.len());
}

/// The translator with the runtime's own `rt_ldmxcsr` / `rt_stmxcsr`, as `hayt-rt` wires it.
mod host {
    use std::ffi::{CString, c_char, c_void};
    use std::sync::{Mutex, OnceLock};

    use hayt_recomp::jit::run::{Jit, Runtime};

    unsafe extern "C" {
        fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    type Load = unsafe extern "C" fn(u32);
    type Store = unsafe extern "C" fn() -> u32;

    static RUNTIME: OnceLock<(Load, Store)> = OnceLock::new();
    static CODE: Mutex<Vec<(u64, usize)>> = Mutex::new(Vec::new());

    /// One runtime for the process: the tests' builds of it are the same.
    pub fn load(path: &std::path::Path) {
        RUNTIME.get_or_init(|| {
            let path = CString::new(path.to_str().unwrap()).unwrap();
            // SAFETY: the library just built, and two of its functions with their C signatures.
            unsafe {
                let lib = dlopen(path.as_ptr(), 2);
                assert!(!lib.is_null());
                let ld = dlsym(lib, c"rt_ldmxcsr".as_ptr());
                let st = dlsym(lib, c"rt_stmxcsr".as_ptr());
                assert!(!ld.is_null() && !st.is_null());
                (std::mem::transmute::<*mut c_void, Load>(ld), std::mem::transmute::<*mut c_void, Store>(st))
            }
        });
    }

    pub fn map(blob: Vec<u8>) -> u64 {
        let blob = blob.leak();
        CODE.lock().unwrap().push((blob.as_ptr() as u64, blob.len()));
        blob.as_ptr() as u64
    }

    fn code_at(t: u64) -> Option<(u64, usize)> {
        CODE.lock().unwrap().iter().copied().find(|&(b, n)| (b..b + n as u64).contains(&t))
    }
    fn resolves(_: u64) -> bool {
        false
    }
    unsafe fn dispatch(_: *mut c_void, t: u64) {
        panic!("no call is expected ({t:#x})");
    }

    /// `rt.h`'s `Cpu`.
    #[repr(C)]
    struct Cpu {
        r: [u64; 16],
        x: [[u64; 2]; 16],
        xh: [[u64; 2]; 16],
        gs_base: u64,
        rip: u64,
    }
    const _: () = assert!(size_of::<Cpu>() == hayt_recomp::jit::CPU_SIZE);

    /// Runs the snippet at `at` with `(a, b, out)`; the 32 words it wrote.
    pub fn call(at: u64, a: u64, b: u64) -> [u64; 32] {
        static JIT: OnceLock<Jit> = OnceLock::new();
        let jit = JIT.get_or_init(|| {
            let &(ldmxcsr, stmxcsr) = RUNTIME.get().unwrap();
            Jit::new(Runtime { resolves, dispatch, code_at, ldmxcsr, stmxcsr })
        });
        let mut out = [0u64; 32];
        let mut stack = [0u64; 64];
        // SAFETY: plain data.
        let mut c: Cpu = unsafe { std::mem::zeroed() };
        (c.r[1], c.r[2], c.r[8]) = (a, b, out.as_mut_ptr() as u64);
        c.r[4] = (stack.as_mut_ptr() as u64 + 8 * 60) | 8;
        // SAFETY: a live Cpu, a stack and a snippet of this file.
        unsafe { jit.run((&raw mut c).cast(), at) }.unwrap();
        out
    }
}

#[test]
fn rounding_control_matches_x86() {
    check("mxcsr_round", 0);
}

#[test]
fn flush_to_zero_and_denormals_are_zero_match_x86() {
    check("mxcsr_both", FTZ | DAZ);
}

#[test]
fn flush_to_zero_alone_matches_x86() {
    check("mxcsr_ftz", FTZ);
}

#[test]
fn denormals_are_zero_alone_matches_x86() {
    check("mxcsr_daz", DAZ);
}

/// The host's float code must not run in the title's mode, and title code must: the boundaries of the
/// runtime with `FPCR` read at each. They are a call from the host, an import and what it calls back, an
/// exception that leaves a callback, and the fallback, which calls the host's COM methods and runs title code.
/// FPCR.AH counts as well: with it set, AVFoundation's own decoder writes outside its picture.
#[test]
fn the_title_s_mode_stops_at_the_host() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("mxcsr_host");
    std::fs::create_dir_all(&dir).unwrap();
    for (name, text) in [
        ("rt.h", hayt_recomp::lift::RT_HEADER),
        ("rt_host.c", hayt_recomp::RT_HOST_C),
        ("host.c", BOUNDARIES),
    ] {
        std::fs::write(dir.join(name), text).unwrap();
    }
    let built = std::process::Command::new("clang")
        .args(hayt_recomp::native_cflags())
        .args(["-DRT_MULTI", "-Wno-unused", "-I"])
        .arg(&dir)
        .arg(dir.join("host.c"))
        .arg(dir.join("rt_host.c"))
        .arg("-o")
        .arg(dir.join("host"))
        .status()
        .unwrap();
    assert!(built.success());
    let out = std::process::Command::new(dir.join("host")).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

const BOUNDARIES: &str = r#"
#include "rt.h"
#include <stdio.h>
#include <string.h>
#include <pthread.h>
#define AH 2ull
/* FIZ, AH, RMode, FZ. */
static u64 mode(void) { u64 v; __asm__ volatile("mrs %0, fpcr" : "=r"(v)); return v & (1ull | AH | 3ull << 22 | 1ull << 24); }
#define TITLE (1ull | 3ull << 22 | 1ull << 24 | (rt_has_afp ? AH : 0)) /* MXCSR 0xffc0: FTZ, DAZ, toward zero */
#define DEFAULT (rt_has_afp ? AH : 0) /* MXCSR 0x1f80 */
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s (fpcr %llx)\n", __LINE__, #x, mode()); failed = 1; } } while (0)
enum { HOST_METHOD = 0x1000, SETS_MODE = 0x2000, KEEPS_MODE = 0x3000, CALLS_BACK = 0x4000, CALLED_BACK = 0x5000, CATCHES = 0x6000, THROWS = 0x7000 };
static int failed;
static u64 want = ~0ull; /* the mode title code has to find */
static u64 host_function, calls_back, catches, throws;
static void plain(void) { CHECK(mode() == 0); }
/* A lifted function of an image of its own. */
static u8 image[32], *image_base;
static int lifted_ran;
static void lifted(Cpu *c) { CHECK(mode() == want); lifted_ran++; c->r[4] += 8; }
static const RtEntry table[] = { { 0x10, lifted, 0 } };
static const unsigned table_n = 1;
static void calling_back(void) {
  CHECK(mode() == 0);
  rt_call_guest(CALLED_BACK, 0, 0, 0, 0);
  CHECK(mode() == 0);
  rt_call_guest((u64)image + 0x10, 0, 0, 0, 0);
  CHECK(mode() == 0);
}
static void calling_back_a_thrower(void) { CHECK(mode() == 0); rt_call_guest(THROWS, 0, 0, 0, 0); CHECK(!"the exception passes"); }
static u64 caught_at;
static void throwing(Cpu *c) {
  X128 x[16]; u64 r[16];
  CHECK(mode() == 0);
  memcpy(r, c->r, sizeof r); memcpy(x, c->x, sizeof x);
  r[4] = caught_at;
  rt_resume(r, x, 0, 0);
}
/* Stands for title code the host runs. */
static void title_code(Cpu *c, u64 target) {
  if (target == SETS_MODE) { rt_ldmxcsr(0xffc0); want = TITLE; }
  CHECK(mode() == want);
  if (target == CALLS_BACK) rt_dispatch_from_fallback(c, calls_back);
  else if (target == THROWS) rt_dispatch_from_fallback(c, throws);
  else if (target == CATCHES) {
    RtFrame fr;
    u64 rsp = c->r[4];
    rt_frame_enter(&fr, c);
    caught_at = rsp - 8;
    if (!_setjmp(fr.jb)) rt_dispatch_from_fallback(c, catches);
    rt_frame_leave(&fr);
    c->r[4] = rsp;
  } else if (target != CALLED_BACK) rt_dispatch_from_fallback(c, host_function);
  CHECK(mode() == want);
  c->r[4] += 8;
}
static void fallback(Cpu *c, u64 target) {
  CHECK(mode() == 0);
  if (target == HOST_METHOD) { c->r[4] += 8; return; }
  rt_guest_mode(1);
  title_code(c, target);
  rt_guest_mode(0);
  CHECK(mode() == 0);
}
static void from_host(u64 target) { rt_call_guest(target, 0, 0, 0, 0); CHECK(mode() == 0); }
static void all(void) {
  from_host(HOST_METHOD);
  from_host(KEEPS_MODE);
  from_host(CALLS_BACK);
  from_host((u64)image + 0x10);
  from_host(CATCHES);
  from_host(KEEPS_MODE);
}
static void *other_thread(void *p) { CHECK(rt_stmxcsr() == 0x1f80); CHECK(mode() == 0); return p; }
static u64 bind(const char *name, void *fn, RtFn raw) {
  RtImport imp = { .name = name, .fn = fn, .raw = raw, .ret = RT_RET_VOID };
  return rt_import_bind(&imp);
}
int main(void) {
  host_function = bind("host_function", (void *)plain, 0);
  calls_back = bind("calls_back", (void *)calling_back, 0);
  catches = bind("catches", (void *)calling_back_a_thrower, 0);
  throws = bind("throws", 0, throwing);
  RtUnit unit = { .tab = table, .n = &table_n, .img = &image_base };
  rt_image_add(image, sizeof image, &unit);
  rt_set_fallback(fallback);
  want = DEFAULT;
  all();
  from_host(SETS_MODE);
  CHECK(rt_stmxcsr() == 0xffc0); /* the guest thread keeps what it set */
  all(); /* and runs in it again */
  CHECK(rt_stmxcsr() == 0xffc0);
  CHECK(lifted_ran == 4);
  pthread_t t; pthread_create(&t, 0, other_thread, 0); pthread_join(t, 0);
  return failed;
}
"#;
