//! Litmus tests of random shape for lifted code built with the native host's flags: two to four threads of loads,
//! stores, fences and exchanges of 1 to 16 bytes. Every outcome seen must be one that x86's memory model (TSO: a
//! store buffer per thread) allows; the allowed set is found by trying every interleaving of that model here.
//!
//! The long mode: `HAYT_FUZZ_LITMUS=<first seed>:<programs>[:<iterations>] cargo test -p hayt-recomp --test
//! litmus_random -- --nocapture`. `HAYT_FUZZ_LITMUS_16=0` leaves the 16-byte accesses out.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[macro_use]
mod common;

use std::collections::{BTreeSet, HashSet};
use std::fmt::Write as _;
use std::process::Command;

use common::*;
use iced_x86::IcedError;
use iced_x86::code_asm::*;

const CFLAGS: &[&str] = &["-arch", "arm64", "-O2", "-ffp-contract=off", "-DRT_TSO", "-DRT_NEON_HELPERS", "-w", "-pthread"];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    Load(usize),
    /// Variable and the value, unique in the program.
    Store(usize, u64),
    Fence,
    Exchange(usize, u64),
}

struct Program {
    /// Bytes each variable is accessed with.
    sizes: Vec<u32>,
    threads: Vec<Vec<Op>>,
}

struct Rng(u64);
impl Rng {
    fn n(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

fn program(seed: u64, wide: bool) -> Program {
    let mut r = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x243f_6a88_85a3_08d3);
    r.n(2);
    r.n(2);
    let vars = 2 + r.n(2);
    let sizes: Vec<u32> = (0..vars).map(|_| [1, 2, 4, 4, 8, 16, 16][r.n(if wide { 7 } else { 5 })]).collect();
    let threads = 2 + r.n(3) / 2 + r.n(8) / 7;
    let mut value = 0;
    let threads = (0..threads)
        .map(|_| {
            (0..2 + r.n(3))
                .map(|_| {
                    let v = r.n(vars);
                    match r.n(16) {
                        0..=6 => Op::Load(v),
                        7..=13 => {
                            value += 1;
                            Op::Store(v, value)
                        }
                        14 if sizes[v] == 4 || sizes[v] == 8 => {
                            value += 1;
                            Op::Exchange(v, value)
                        }
                        _ => Op::Fence,
                    }
                })
                .collect()
        })
        .collect();
    Program { sizes, threads }
}

/// Loads and exchanges in thread `t` before op `k` of all threads: the slot of its result.
fn slot(p: &Program, t: usize, k: usize) -> usize {
    let results = |ops: &[Op]| ops.iter().filter(|o| matches!(o, Op::Load(_) | Op::Exchange(..))).count();
    p.threads[..t].iter().map(|x| results(x)).sum::<usize>() + results(&p.threads[t][..k])
}

fn results(p: &Program) -> usize {
    slot(p, p.threads.len() - 1, p.threads.last().unwrap().len())
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct State {
    pc: Vec<u8>,
    buffer: Vec<Vec<(u8, u64)>>,
    memory: Vec<u64>,
    got: Vec<u64>,
}

/// Every final state of the model: the results, then the variables.
fn allowed(p: &Program) -> BTreeSet<Vec<u64>> {
    let n = p.threads.len();
    let start = State { pc: vec![0; n], buffer: vec![vec![]; n], memory: vec![0; p.sizes.len()], got: vec![0; results(p)] };
    let (mut seen, mut work, mut out) = (HashSet::new(), vec![start], BTreeSet::new());
    while let Some(s) = work.pop() {
        let mut moved = false;
        for t in 0..n {
            if let Some(&(v, x)) = s.buffer[t].first() {
                let mut q = s.clone();
                q.buffer[t].remove(0);
                q.memory[v as usize] = x;
                moved = true;
                if seen.insert(q.clone()) {
                    work.push(q);
                }
            }
            let k = s.pc[t] as usize;
            let Some(&op) = p.threads[t].get(k) else { continue };
            let mut q = s.clone();
            q.pc[t] += 1;
            match op {
                Op::Load(v) => {
                    let mine = s.buffer[t].iter().rev().find(|e| e.0 as usize == v);
                    q.got[slot(p, t, k)] = mine.map_or(s.memory[v], |e| e.1);
                }
                Op::Store(v, x) => q.buffer[t].push((v as u8, x)),
                Op::Fence => {
                    if !s.buffer[t].is_empty() {
                        continue;
                    }
                }
                Op::Exchange(v, x) => {
                    if !s.buffer[t].is_empty() {
                        continue;
                    }
                    q.got[slot(p, t, k)] = s.memory[v];
                    q.memory[v] = x;
                }
            }
            moved = true;
            if seen.insert(q.clone()) {
                work.push(q);
            }
        }
        if !moved {
            out.insert(s.got.iter().chain(&s.memory).copied().collect());
        }
    }
    out
}

/// Thread `t` of `p`: rcx = the variables, 128 bytes apart, rdx = the results, 16 bytes each.
fn thread(a: &mut CodeAssembler, p: &Program, t: usize) -> Result<(), IcedError> {
    let scalar = [r8, r9, r10, r11];
    let low = [r8d, r9d, r10d, r11d];
    let wide = [xmm0, xmm1, xmm2, xmm3];
    let value = [xmm4, xmm5, xmm6, xmm7];
    let ops = &p.threads[t];
    // The wide values are made first, so that nothing but the access itself is at each op.
    let mut stores = 0;
    for op in ops {
        if let Op::Store(v, x) = *op
            && p.sizes[v] == 16
        {
            a.mov(rax, x)?;
            a.movq(value[stores], rax)?;
            a.punpcklqdq(value[stores], value[stores])?;
            stores += 1;
        }
    }
    let (mut loads, mut stores) = (0, 0);
    for op in ops {
        match *op {
            Op::Load(v) => {
                let at = rcx + 128 * v as i32;
                match p.sizes[v] {
                    1 => a.movzx(low[loads], byte_ptr(at))?,
                    2 => a.movzx(low[loads], word_ptr(at))?,
                    4 => a.mov(low[loads], dword_ptr(at))?,
                    8 => a.mov(scalar[loads], qword_ptr(at))?,
                    _ => a.movdqa(wide[loads], xmmword_ptr(at))?,
                }
                loads += 1;
            }
            Op::Store(v, x) => {
                let at = rcx + 128 * v as i32;
                match p.sizes[v] {
                    1 => a.mov(byte_ptr(at), x as i32)?,
                    2 => a.mov(word_ptr(at), x as i32)?,
                    4 => a.mov(dword_ptr(at), x as i32)?,
                    8 => a.mov(qword_ptr(at), x as i32)?,
                    _ => {
                        a.movdqa(xmmword_ptr(at), value[stores])?;
                        stores += 1;
                    }
                }
            }
            Op::Fence => a.mfence()?,
            Op::Exchange(v, x) => {
                let at = rcx + 128 * v as i32;
                a.mov(low[loads], x as i32)?;
                if p.sizes[v] == 4 {
                    a.xchg(dword_ptr(at), low[loads])?;
                } else {
                    a.xchg(qword_ptr(at), scalar[loads])?;
                }
                loads += 1;
            }
        }
    }
    let mut k = 0;
    for op in ops {
        let (v, exchange) = match *op {
            Op::Load(v) => (v, false),
            Op::Exchange(v, _) => (v, true),
            _ => continue,
        };
        let at = rdx + 16 * (slot(p, t, 0) + k) as i32;
        if p.sizes[v] == 16 && !exchange {
            a.movdqu(xmmword_ptr(at), wide[k])?;
        } else {
            a.mov(qword_ptr(at), scalar[k])?;
        }
        k += 1;
    }
    a.ret()
}

const DRIVER: &str = r#"#include "harness.h"
#include <pthread.h>
typedef struct { int threads, vars, results; int size[4]; u32 rva[4]; } Test;
static _Alignas(256) u8 mem[1024], got[1024];
static struct { _Alignas(128) int count; _Alignas(128) int sense; } bar;
static long iters;
static const Test *cur;
enum { KEYS = 32, SEEN = 4096 };
static u64 seen[SEEN][KEYS]; static int nseen;
static void barrier(int *local) {
  *local = !*local;
  if (__atomic_add_fetch(&bar.count, 1, __ATOMIC_SEQ_CST) == cur->threads) {
    __atomic_store_n(&bar.count, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&bar.sense, *local, __ATOMIC_RELEASE);
  } else { for (int n = 0; __atomic_load_n(&bar.sense, __ATOMIC_ACQUIRE) != *local; n++) if (n > 20000) sched_yield(); }
}
static void record(void) {
  u64 k[KEYS] = {0}; int n = 0, torn = 0;
  for (int r = 0; r < cur->results; r++) { u64 lo, hi; memcpy(&lo, got + 16 * r, 8); memcpy(&hi, got + 16 * r + 8, 8); k[n++] = lo; if (hi && hi != lo) torn = 1; }
  for (int v = 0; v < cur->vars; v++) { u64 x = 0; memcpy(&x, mem + 128 * v, cur->size[v] > 8 ? 8 : cur->size[v]); k[n++] = x; }
  k[KEYS - 1] = torn;
  for (int i = 0; i < nseen; i++) if (!memcmp(seen[i], k, sizeof k)) return;
  if (nseen < SEEN) memcpy(seen[nseen++], k, sizeof k);
}
static void *worker(void *arg) {
  int t = (int)(long)arg, local = 0;
  u64 s = 0x9E3779B97F4A7C15ull * (t + 1);
  for (long it = 0; it < iters; it++) {
    barrier(&local);
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    /* The variables' lines move between the cores: touch some before, so that hits and misses mix. */
    if (s & 256) { (void)*(volatile u8 *)(mem + 128 * ((s >> 9) % cur->vars) + 64); }
    if (s & 512) { __builtin_prefetch(mem + 128 * ((s >> 11) % cur->vars), 1); }
    for (u64 k = s % ((s >> 20 & 1) ? 12 : 96); k; k--) __asm__ volatile("" ::: "memory");
    u64 args[2] = { (u64)mem, (u64)got };
    rt_call_guest((u64)(IMG + cur->rva[t]), args, 2, 0, 0);
    barrier(&local);
    if (t == 0) { record(); memset(mem, 0, sizeof mem); memset(got, 0, sizeof got); __atomic_thread_fence(__ATOMIC_SEQ_CST); }
  }
  return 0;
}
"#;

const MAIN: &str = r#"
int main(int argc, char **argv) {
  (void)argc; load_image(argv[1]); iters = atol(argv[2]);
  for (unsigned p = 0; p < sizeof tests / sizeof *tests; p++) {
    cur = &tests[p]; nseen = 0; bar.count = bar.sense = 0;
    pthread_t th[4];
    for (int t = 0; t < cur->threads; t++) pthread_create(&th[t], 0, worker, (void *)(long)t);
    for (int t = 0; t < cur->threads; t++) pthread_join(th[t], 0);
    for (int i = 0; i < nseen; i++) {
      printf("%u %llu", p, (unsigned long long)seen[i][KEYS - 1]);
      for (int k = 0; k < cur->results + cur->vars; k++) printf(" %llu", (unsigned long long)seen[i][k]);
      printf("\n");
    }
    fflush(stdout);
  }
  return 0;
}
"#;

/// Builds and runs the programs; returns what each showed that the model forbids.
fn run_programs(label: &str, programs: &[Program], iterations: u64) -> Vec<String> {
    let mut cases = vec![];
    for (n, p) in programs.iter().enumerate() {
        for t in 0..p.threads.len() {
            let (sizes, threads) = (p.sizes.clone(), p.threads.clone());
            cases.push(case("litmus", format!("p{n}t{t}"), Kind::Int, move |a, _| {
                thread(a, &Program { sizes: sizes.clone(), threads: threads.clone() }, t)
            }));
        }
    }
    let (dir, spans) = prepare(label, &cases, 0);
    write_runtime(&dir);
    let mut driver = String::from(DRIVER);
    driver.push_str("static const Test tests[] = {\n");
    let mut at = 0;
    for p in programs {
        let n = p.threads.len();
        let list = |v: Vec<String>| v.join(",");
        writeln!(
            driver,
            "  {{ {n}, {}, {}, {{ {} }}, {{ {} }} }},",
            p.sizes.len(),
            results(p),
            list(p.sizes.iter().map(ToString::to_string).collect()),
            list(spans[at..at + n].iter().map(|s| format!("{:#x}", s.0)).collect()),
        )
        .unwrap();
        at += n;
    }
    driver.push_str("};\n");
    driver.push_str(MAIN);
    std::fs::write(dir.join("litmus.c"), driver).unwrap();
    run(Command::new("clang").current_dir(&dir).args(CFLAGS).args(["-DLIFTED", "litmus.c", "unit.c", "rt_host.c", "-o", "litmus"]));
    let out = run(Command::new(dir.join("litmus")).arg("image.bin").arg(iterations.to_string()).current_dir(&dir));
    let models: Vec<_> = programs.iter().map(allowed).collect();
    let mut bad = vec![None; programs.len()];
    for line in out.lines() {
        let v: Vec<u64> = line.split_whitespace().map(|x| x.parse().unwrap()).collect();
        let (n, torn, state) = (v[0] as usize, v[1], v[2..].to_vec());
        if torn != 0 || !models[n].contains(&state) {
            let p = &programs[n];
            bad[n] = Some(format!(
                "program {n}: sizes {:?}, threads {:?}: forbidden outcome (loads then variables) {state:?}, torn {torn}",
                p.sizes, p.threads
            ));
        }
    }
    bad.into_iter().flatten().collect()
}

#[test]
fn random_litmus_shapes_stay_within_tso() {
    if !have_tools() {
        eprintln!("skipped: needs clang");
        return;
    }
    let long = std::env::var("HAYT_FUZZ_LITMUS").ok();
    let wide = std::env::var("HAYT_FUZZ_LITMUS_16").map_or(long.is_some(), |v| v != "0");
    let (first, count, iterations) = match &long {
        Some(v) => {
            let mut p = v.split(':').map(|x| x.parse::<u64>().expect("HAYT_FUZZ_LITMUS=<seed>:<programs>[:<iterations>]"));
            (p.next().unwrap(), p.next().unwrap_or(40), p.next().unwrap_or(20_000))
        }
        None => (1, 24, 3000),
    };
    let programs: Vec<_> = (first..first + count).map(|s| program(s, wide)).collect();
    let bad = run_programs(&format!("litmus_random_{first}"), &programs, iterations);
    eprintln!("seeds {first}..{}: {count} programs x {iterations} iterations, {} with outcomes outside TSO", first + count, bad.len());
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Message passing with 16-byte accesses (`movdqa`): the store and load order is x86's for those too.
#[test]
#[ignore = "shows what the lifted code's plain 16-byte accesses allow"]
fn message_passing_with_sixteen_byte_accesses() {
    if !have_tools() {
        return;
    }
    let mp = |data: u32, flag: u32| Program {
        sizes: vec![data, flag],
        threads: vec![vec![Op::Store(0, 1), Op::Store(1, 2)], vec![Op::Load(1), Op::Load(0)]],
    };
    let programs = [mp(4, 16), mp(16, 4), mp(16, 16), mp(8, 8)];
    let bad = run_programs("litmus_mp16", &programs, 2_000_000);
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
